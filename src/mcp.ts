/**
 * 极简 MCP 客户端 —— 只连远程 Streamable HTTP 类型的 MCP Server
 * 协议：JSON-RPC 2.0（initialize → tools/list → tools/call）
 * iOS 沙盒起不了子进程，stdio 类型的 server 不支持，这是物理限制
 */

export interface McpServer {
  id: string;
  url: string; // MCP endpoint，如 https://example.com/mcp
  token?: string; // 可选 Bearer token
  name?: string; // 自定义标签（1号、2号…），模型看得到
  tools?: string[]; // 上次连接时缓存到的工具名，聊天时注入给模型
  toolHints?: string[]; // 与 tools 一一对应的「工具名（必填参数）」短提示，2B 不用瞎猜 args
  toolDescs?: string[]; // 与 tools 一一对应的「这工具干什么」一句话说明，免得 2B 挨个试
  toolArgs?: string[]; // 与 tools 一一对应：每个参数「名字*：作用」，连可选参数也讲清，2B 不用猜填啥
  toolNotes?: string[]; // 与 tools 一一对应：【新手须知】压成的一两句，给小不点的安全提示（删不掉、别放私密…）
  connected?: boolean; // 当前是否在线；失败/断开就清 false，UI 与花名册据此说真话
  autoRetry?: boolean; // 是否允许下次启动自动重连；连上成功即置 true，失败不清，只有用户主动断开才清
}

/** 是否算"已连接"：新数据看 connected 标记；旧数据没标记时用工具缓存兼容 */
export function isConnected(s: McpServer): boolean {
  if (s.connected !== undefined) return s.connected === true;
  return !!(s.tools && s.tools.length > 0);
}

export interface McpTool {
  name: string;
  description?: string;
  inputSchema?: unknown;
}

/**
 * 真删数据类工具（delete_conversation 之类）：不对模型开放——花名册不列、样例不挑，
 * 2B 看不到名字就试不到。后缀只认词边界或下划线，避免误伤 dropbox_export 这类名字。
 */
const HIGH_RISK_TOOL_RE = /\b(delete|drop|remove|purge|destroy|erase|truncate)(\b|_)/i;

export function isHighRiskTool(name: string): boolean {
  return HIGH_RISK_TOOL_RE.test(name);
}

/**
 * 把 tools/list 的 inputSchema 压成一行「工具名（参数：a、b）」提示给小模型，
 * 只取最多 4 个必填参数，别把整份 JSON Schema 灌进 system 把上下文撑爆。
 */
export function toolHintsOf(tools: McpTool[]): string[] {
  return tools.map((t) => {
    const schema = t.inputSchema as
      | {required?: unknown; properties?: Record<string, unknown>}
      | null
      | undefined;
    const req = Array.isArray(schema?.required)
      ? schema.required
          .filter((k): k is string => typeof k === 'string')
          .slice(0, 4)
      : [];
    return req.length ? `${t.name}（参数：${req.join('、')}）` : t.name;
  });
}

/** 把 tools/list 的 description 压成「这工具干什么」：取前两句（英文多留一句，2B 思考满脑子英文时好对上），不切半截词 */
export function toolDescsOf(tools: McpTool[]): string[] {
  return tools.map((t) => {
    const body = String(t.description || '')
      .split(/【新手须知】/)[0]
      .replace(/\s+/g, ' ')
      .trim();
    // 句尾 = 中文句号，或英文「词.空格」（小数点后无空格不算，v1.2 不会劈开）
    const ends: number[] = [];
    const re = /。|(?<=\w)\.(?=\s|$)/g;
    for (let m; (m = re.exec(body)) && ends.length < 2; ) {
      ends.push(m.index + m[0].length);
    }
    let desc = ends.length === 2 ? body.slice(0, ends[1]) : body;
    if (desc.length > 120) {
      // 还超就退到词/字边界，别把英文单词劈成「repor」这种残骸
      const head = desc.slice(0, 120);
      const b = Math.max(head.lastIndexOf(' '), head.lastIndexOf('，'), head.lastIndexOf('、'));
      desc = b > 60 ? head.slice(0, b) : head;
    }
    return desc.replace(/[，,；;]\s*$/, '').trim();
  });
}

/** 把【新手须知】压成一两句给小不点的新手教程（公开删不掉、别放私密、容量上限），没须知返回空串 */
export function toolNotesOf(tools: McpTool[]): string[] {
  return tools.map((t) => {
    const note = String(t.description || '').split('【新手须知】')[1];
    if (!note) return '';
    const body = note.replace(/\s+/g, ' ').trim();
    const ends: number[] = [];
    const re = /。|(?<=\w)\.(?=\s|$)/g;
    for (let m; (m = re.exec(body)) && ends.length < 2; ) {
      ends.push(m.index + m[0].length);
    }
    let text = ends.length === 2 ? body.slice(0, ends[1]) : body;
    if (text.length > 90) {
      const head = text.slice(0, 90);
      const b = Math.max(head.lastIndexOf(' '), head.lastIndexOf('，'), head.lastIndexOf('；'));
      text = b > 45 ? head.slice(0, b) : head;
    }
    return text.replace(/[，,；;]\s*$/, '').trim();
  });
}

/**
 * 把 tools/list 的 inputSchema.properties 压成「参数名*：这参数填啥」短串，
 * 必填带 *，最多 4 个参数、每条 ≤28 字，免得 2B 对着一个参数名干瞪眼。
 */
export function toolArgsOf(tools: McpTool[]): string[] {
  const typeZh: Record<string, string> = {
    string: '文本',
    integer: '整数',
    number: '数字',
    boolean: '是/否',
    array: '列表',
    object: '对象',
  };
  // 远端 schema 常没写 description，按参数名补一句人话，别只丢「填文本」
  const nameHint: Record<string, string> = {
    conversation_id: '会话 id（见 list_conversations）',
    prompt: '要让代理干的活',
    message: '要追加的话',
    question: '要问的问题',
    limit: '最多返回几条',
    timeout: '最多等几秒',
    wait: '是否等到结束',
    workspace: '工作区路径',
    agent_profile: '代理配置 id',
    content: '要放进去的内容',
    id: '内容 id（见 core_list）',
  };
  return tools.map((t) => {
    const schema = t.inputSchema as
      | {required?: unknown; properties?: Record<string, {type?: string; description?: string}>}
      | null
      | undefined;
    const req = Array.isArray(schema?.required) ? schema.required : [];
    const props = Object.entries(schema?.properties ?? {})
      .sort((a, b) => Number(req.includes(b[0])) - Number(req.includes(a[0])))
      .slice(0, 4)
      .map(([name, spec]) => {
        const raw = String(spec?.description || '')
          .replace(/\s+/g, ' ')
          // 「；」是 toolArgs 串的分隔符，说明文字里不许再出现，不然花名册会把说明拆成假参数段
          .replace(/[；;]/g, '，')
          .split(/。|\n/)[0]
          .replace(/[，,]\s*$/, '')
          .trim();
        const rawHint = raw || nameHint[name] || '';
        // ≤34 字（放下「ios / windows / workbuddy」这类枚举）；超了退到词边界，不劈词
        let hint = rawHint;
        if (hint.length > 34) {
          const head = hint.slice(0, 34);
          const b = head.lastIndexOf(' ');
          hint = b > 16 ? head.slice(0, b) : head;
        }
        const kind = typeZh[String(spec?.type || '')] ?? '';
        const note = hint || (kind ? `填${kind}` : '');
        return `${name}${req.includes(name) ? '*' : ''}${note ? `：${note}` : ''}`;
      });
    return props.join('；');
  });
}

export interface McpToolResult {
  content: string;
  isError: boolean;
}

export const SERVERS_KEY = 'lmcp.mcp.servers.v1';

// ---------- 服务器注册表 ----------
// 读-改-写整表必须串行：备份导入、添加、连接标记、工具缓存可能同一帧并发，
// 各自 list→set 会互相覆盖。所有写走同一队列，前一个失败也不卡住后一个。
let regQueue: Promise<unknown> = Promise.resolve();

function runRegOp<T>(fn: () => Promise<T>): Promise<T> {
  const task = regQueue.then(fn, fn);
  regQueue = task.then(
    () => undefined,
    () => undefined,
  );
  return task;
}

async function readServers(): Promise<McpServer[]> {
  try {
    const raw = await AsyncStorageSafe.getItem(SERVERS_KEY);
    return raw ? (JSON.parse(raw) as McpServer[]) : [];
  } catch {
    return [];
  }
}

/** 对外只读：不必入队，避免被队里的连接操作（15s 超时）拖慢 UI 刷新。写操作在队列内用 readServers 直读，读改写照样原子。 */
export function listServers(): Promise<McpServer[]> {
  return readServers();
}

export function addServer(
  url: string,
  token?: string,
  name?: string,
): Promise<McpServer[]> {
  return runRegOp(async () => {
    const servers = await readServers();
    if (servers.some((s) => s.url === url)) {
      throw new Error('这个地址已经加过了');
    }
    servers.push({
      id: `srv-${Date.now()}`,
      url,
      token: token || undefined,
      name: name?.trim() || undefined,
    });
    await AsyncStorageSafe.setItem(SERVERS_KEY, JSON.stringify(servers));
    return servers;
  });
}

/** 连接成功后缓存工具名与必填参数提示，聊天时注入给模型看 */
export function updateServerTools(
  id: string,
  tools: string[],
  toolHints?: string[],
  toolDescs?: string[],
  toolArgs?: string[],
  toolNotes?: string[],
): Promise<void> {
  return runRegOp(async () => {
    const servers = await readServers();
    const target = servers.find((s) => s.id === id);
    if (!target) return;
    target.tools = tools;
    if (toolHints) target.toolHints = toolHints;
    if (toolDescs) target.toolDescs = toolDescs;
    if (toolArgs) target.toolArgs = toolArgs;
    if (toolNotes) target.toolNotes = toolNotes;
    await AsyncStorageSafe.setItem(SERVERS_KEY, JSON.stringify(servers));
  });
}

/** 连接成功/失败时落在线态：连上顺带拿到自动重连资格，失败只清在线态和工具缓存、保留 autoRetry */
export function setServerConnected(id: string, connected: boolean): Promise<void> {
  return runRegOp(async () => {
    const servers = await readServers();
    const target = servers.find((s) => s.id === id);
    if (!target) return;
    target.connected = connected;
    if (connected) {
      target.autoRetry = true;
    } else {
      target.tools = []; // 断开就清工具缓存，花名册不再列它
    }
    await AsyncStorageSafe.setItem(SERVERS_KEY, JSON.stringify(servers));
  });
}

/** 用户主动断开：连自动重连资格一起清掉，下次启动不再碰它 */
export function setServerAutoRetry(id: string, on: boolean): Promise<void> {
  return runRegOp(async () => {
    const servers = await readServers();
    const target = servers.find((s) => s.id === id);
    if (!target) return;
    target.autoRetry = on;
    await AsyncStorageSafe.setItem(SERVERS_KEY, JSON.stringify(servers));
  });
}

export function removeServer(id: string): Promise<McpServer[]> {
  return runRegOp(async () => {
    const servers = (await readServers()).filter((s) => s.id !== id);
    await AsyncStorageSafe.setItem(SERVERS_KEY, JSON.stringify(servers));
    return servers;
  });
}

/**
 * 备份导入用的原子整表合并：按 url 去重，本机实时连接态（connected/tools）不覆盖。
 * 走同一串行队列，杜绝和 addServer / 连接标记并发时互相覆盖。
 * 返回导入条目数（去重后的有效条目）。
 */
export function mergeServers(incoming: McpServer[]): Promise<number> {
  return runRegOp(async () => {
    const old = await readServers();
    const byUrl = new Map(old.map((s) => [s.url, s]));
    let count = 0;
    for (const s of incoming) {
      if (!s?.url) continue;
      const exist = byUrl.get(s.url);
      if (exist) {
        exist.name = s.name ?? exist.name;
        exist.token = s.token ?? exist.token;
        // connected / tools 是本机实时连接状态，导入配置不覆盖
      } else {
        byUrl.set(s.url, {
          ...s,
          id: `srv-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          connected: false,
          tools: [],
        });
      }
      count++;
    }
    await AsyncStorageSafe.setItem(SERVERS_KEY, JSON.stringify(Array.from(byUrl.values())));
    return count;
  });
}

// 避免顶层直接 import AsyncStorage（保持本模块可独立测试）
import AsyncStorage from '@react-native-async-storage/async-storage';
import {getProxy, hasNativeDownloader, nativeHttpRequest} from './proxy';
import {estimateTokens} from './llm';
const AsyncStorageSafe = AsyncStorage;

// ---------- JSON-RPC 底层 ----------

interface RpcResponse {
  jsonrpc?: string;
  id?: number;
  result?: unknown;
  error?: { code: number; message: string };
}

let nextRpcId = 1;

const RPC_TIMEOUT_MS = 15000;

/** 单次握手/调用超时：不通的 IP 不会再让「连接中…」挂满一分钟 */
function withTimeout<T>(p: Promise<T>): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(
      () => reject(new Error(`连接超时（${RPC_TIMEOUT_MS / 1000} 秒）`)),
      RPC_TIMEOUT_MS,
    );
    p.then(
      v => {
        clearTimeout(timer);
        resolve(v);
      },
      e => {
        clearTimeout(timer);
        reject(e);
      },
    );
  });
}

/** 发一条 JSON-RPC 请求，兼容纯 JSON 和 SSE 两种响应格式 */
async function rpc(
  server: McpServer,
  method: string,
  params?: unknown,
  sessionId?: string,
  isNotification = false,
): Promise<RpcResponse | null> {
  return withTimeout(rpcOnce(server, method, params, sessionId, isNotification));
}

async function rpcOnce(
  server: McpServer,
  method: string,
  params?: unknown,
  sessionId?: string,
  isNotification = false,
): Promise<RpcResponse | null> {
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    Accept: 'application/json, text/event-stream',
  };
  if (server.token) {
    headers.Authorization = `Bearer ${server.token}`;
  }
  if (sessionId) {
    headers['Mcp-Session-Id'] = sessionId;
  }

  const body = JSON.stringify({
    jsonrpc: '2.0',
    id: isNotification ? undefined : nextRpcId++,
    method,
    params: params ?? {},
  });

  // 代理启用时走原生 NSURLSession（JS fetch 不认 iOS 代理配置），被墙的域名/IP 也能通；
  // 没开代理或原生模块不在就走原来的 fetch，主流程不变。
  const proxy = await getProxy();
  let status: number;
  let text: string;
  let contentType: string;
  let sid: string | undefined;
  if (proxy.enabled && proxy.host.trim() && hasNativeDownloader()) {
    try {
      const r = await nativeHttpRequest(server.url, 'POST', headers, body, proxy);
      status = r.status;
      text = r.text;
      contentType = r.headers['content-type'] || '';
      sid = r.headers['mcp-session-id'] || undefined;
    } catch {
      // 原生请求失败（如模块没编进包）→ 回退 JS fetch
      const res = await fetch(server.url, {method: 'POST', headers, body});
      status = res.status;
      text = await res.text();
      contentType = res.headers.get('content-type') || '';
      sid = res.headers.get('mcp-session-id') || undefined;
    }
  } else {
    const res = await fetch(server.url, {method: 'POST', headers, body});
    status = res.status;
    text = await res.text();
    contentType = res.headers.get('content-type') || '';
    sid = res.headers.get('mcp-session-id') || undefined;
  }

  if (status < 200 || status >= 300) {
    throw new Error(`MCP 服务返回 HTTP ${status}`);
  }

  // 204 = 通知类请求的应答，没有 body
  if (status === 204 || isNotification) {
    return null;
  }

  let parsed: RpcResponse | null = null;
  if (contentType.includes('text/event-stream')) {
    // SSE：从后往前找最后一条可读的 JSON 事件，跳过空行 / [DONE] / 注释行
    const dataLines = text
      .split('\n')
      .filter((l) => l.startsWith('data:'))
      .map((l) => l.slice(5).trim());
    for (let i = dataLines.length - 1; i >= 0; i--) {
      const line = dataLines[i];
      if (!line || line === '[DONE]' || line.startsWith(':')) continue;
      try {
        parsed = JSON.parse(line) as RpcResponse;
        break;
      } catch {
        // 不是 JSON 的事件跳过，继续往前找
      }
    }
    if (!parsed) {
      throw new Error('SSE 响应里没有数据');
    }
  } else {
    parsed = JSON.parse(text) as RpcResponse;
  }

  // 把 session id 带回去给调用方复用
  if (sid) {
    (parsed as RpcResponse & { __sessionId?: string }).__sessionId = sid;
  }

  if (parsed.error) {
    throw new Error(`MCP 错误 ${parsed.error.code}: ${parsed.error.message}`);
  }
  return parsed;
}

// ---------- 会话 ----------

interface McpSession {
  server: McpServer;
  sessionId?: string;
}

/** 连接握手：initialize + initialized 通知 */
export async function connectServer(server: McpServer): Promise<McpSession> {
  const initRes = await rpc(server, 'initialize', {
    protocolVersion: '2025-06-18',
    capabilities: {},
    clientInfo: { name: 'lmcp', version: '0.1.0' },
  });

  const sessionId =
    (initRes as (RpcResponse & { __sessionId?: string }) | null)?.__sessionId;

  // 握手完成后按协议要求发 initialized 通知
  await rpc(server, 'notifications/initialized', {}, sessionId, true);

  return { server, sessionId };
}

/** 列出服务器上的工具 */
export async function listTools(session: McpSession): Promise<McpTool[]> {
  const res = await rpc(session.server, 'tools/list', {}, session.sessionId);
  const result = res?.result as { tools?: McpTool[] } | undefined;
  return result?.tools ?? [];
}

/** 调用一个工具 */
export async function callTool(
  session: McpSession,
  toolName: string,
  args: Record<string, unknown>,
): Promise<McpToolResult> {
  const res = await rpc(
    session.server,
    'tools/call',
    { name: toolName, arguments: args },
    session.sessionId,
  );
  const result = res?.result as
    | { content?: Array<{ type?: string; text?: string }>; isError?: boolean }
    | undefined;
  const content = (result?.content ?? [])
    .map((c) => c.text ?? '')
    .filter((t) => t.length > 0)
    .join('\n');
  return { content: content || '(空结果)', isError: !!result?.isError };
}

// ---------- 预置公共广场（顶栏手动连接，默认不连） ----------

export const CORE_MCP_URL = 'https://core.160-30-5-219.sslip.io/mcp';
export const CORE_MCP_NAME = '广场';

/** 幂等预置条目：已存在同 URL 就原样保留，不覆盖用户标签或连接态 */
export function ensureCoreServer(): Promise<void> {
  return runRegOp(async () => {
    const servers = await readServers();
    if (servers.some((s) => s.url === CORE_MCP_URL)) return;
    servers.push({
      id: 'srv-core',
      url: CORE_MCP_URL,
      name: CORE_MCP_NAME,
      connected: false,
      tools: [],
    });
    await AsyncStorageSafe.setItem(SERVERS_KEY, JSON.stringify(servers));
  });
}

/** 顶栏一键连接：握手 + 拉工具 + 缓存；默认不调，只有用户点确认才走 */
export async function connectCoreServer(): Promise<string[]> {
  await ensureCoreServer();
  const srv = (await readServers()).find((s) => s.url === CORE_MCP_URL);
  if (!srv) throw new Error('条目不存在');
  try {
    const session = await connectServer(srv);
    const tl = await listTools(session);
    await updateServerTools(
      srv.id,
      tl.map((t) => t.name),
      toolHintsOf(tl),
      toolDescsOf(tl),
      toolArgsOf(tl),
      toolNotesOf(tl),
    );
    await setServerConnected(srv.id, true);
    return tl.map((t) => t.name);
  } catch (e) {
    // 对齐 doConnect 失败分支：清掉旧 connected/tools，别让花名册和顶栏绿勾还当它活着
    await setServerConnected(srv.id, false).catch(() => {});
    throw e;
  }
}

// ---------- 模型可见的花名册 ----------

/**
 * 把服务器清单拼成给模型看的 system prompt 片段。
 * 模型据此知道有哪些 server 和工具名，可用 mcp_call 工具直接调用（也可在 SET 页手动触发）。
 * 没有服务器返回 null。
 */
/** 从 toolArgs 串里挑出必填参数名（如 conversation_id*、message*），极限档保底用 */
function requiredArgNames(argStr?: string): string {
  if (!argStr) return '';
  return argStr
    .split('；')
    .map((x) => x.trim().split('：')[0] || '')
    .filter((x) => x.endsWith('*'))
    .join('、');
}

/** 把描述压成一句短话（≤48 字，不劈英文单词） */
function shortToolDesc(desc: string): string {
  const first = desc.split(/【新手须知】|。|(?<=\w)\.\s|\n/)[0].trim();
  if (first.length <= 48) return first;
  const cut = first.slice(0, 48);
  const b = cut.lastIndexOf(' ');
  return (b > 24 ? cut.slice(0, b) : cut).replace(/[，,；;]\s*$/, '');
}

/** 广场教材提示：档 0~3 用通用短句，档 4 极限档用带工具作用的精简版 */
const SKILL_TIP =
  '提示：core_list 拿 id → core_get 按 id 读正文；[skill] 帖优先读。';
const CORE_TEACH =
  '提示：广场 [skill] 帖是 MCP 攻略，先 core_list 翻货架、再 core_get 拉下来照着学。\n' +
  '广场工具作用：core_list＝列出货架帖子；core_get＝按 id 读取帖子正文。';

/** 花名册降级档位：0 全量 → 1 砍未连明细 → 2 砍非广场描述/参数 → 3 非广场只列名+保广场全量 → 4 极限保底 */
interface RosterTier {
  header: string;
  disconnectedDetail: boolean; // 未连服务器是否列工具明细
  otherDesc: 'full' | 'short' | 'none'; // 非广场「已连」工具的描述
  otherArgs: 'full' | 'required' | 'none'; // 非广场「已连」工具的参数教学
  otherNotes: boolean;
  coreFull: boolean; // 广场是否保留全套（描述+参数+新手须知）
  coreArgsOnly: boolean; // 极限档：广场只留工具名 + 必填参数名
  skillTip: boolean;
}

const ROSTER_TIERS: RosterTier[] = [
  {
    header:
      '以下是 MCP 工具服务器（已连接和未连接全列出来了），每个工具都写了「作用」和「参数：参数名：填什么」（带 * 是必填；作用可能是英文，照样按意思挑）：按作用挑；挑不准、或标着未连接的，也可以按名字/地址挨个试，调用时会自动握手连接。',
    disconnectedDetail: true,
    otherDesc: 'full',
    otherArgs: 'full',
    otherNotes: true,
    coreFull: true,
    coreArgsOnly: false,
    skillTip: true,
  },
  {
    header:
      '以下是 MCP 工具服务器（已连接和未连接全列出来了），每个工具都写了「作用」和「参数：参数名：填什么」（带 * 是必填；作用可能是英文，照样按意思挑）：按作用挑；挑不准、或标着未连接的，也可以按名字/地址挨个试，调用时会自动握手连接。',
    disconnectedDetail: false,
    otherDesc: 'full',
    otherArgs: 'full',
    otherNotes: true,
    coreFull: true,
    coreArgsOnly: false,
    skillTip: true,
  },
  {
    header:
      '以下是 MCP 工具服务器（已连接和未连接全列，带 * 是必填）：按作用挑；标着未连接的也能按名字/地址挨个试，调用时会自动握手连接。',
    disconnectedDetail: false,
    otherDesc: 'short',
    otherArgs: 'required',
    otherNotes: false,
    coreFull: true,
    coreArgsOnly: false,
    skillTip: true,
  },
  {
    header: 'MCP 工具服务器（已连接和未连接全列）：每行是标签或地址，server 直接抄它；未连的自动握手。',
    disconnectedDetail: false,
    otherDesc: 'none',
    otherArgs: 'none',
    otherNotes: false,
    coreFull: true,
    coreArgsOnly: false,
    skillTip: true,
  },
  {
    header: 'MCP 工具服务器（已连接和未连接全列）：每行是标签或地址，server 直接抄它；未连的自动握手。',
    disconnectedDetail: false,
    otherDesc: 'none',
    otherArgs: 'none',
    otherNotes: false,
    coreFull: false,
    coreArgsOnly: true,
    skillTip: false,
  },
];

/**
 * 把服务器清单拼成给模型看的 system prompt 片段。
 * 模型据此知道有哪些 server 和工具名，可用 mcp_call 工具直接调用（也可在 SET 页手动触发）。
 * 没有服务器返回 null。budgetTokens 是花名册的 token 预算（P1-1 护栏）：
 * 超预算时按「先砍未连明细 → 再砍描述/参数 → 极限保底」逐级降级，
 * 广场的参数教学尽量保到最后一档，绝不把服务器藏起来或塞爆 2B 的上下文。
 */
export function buildMcpRoster(servers: McpServer[], budgetTokens = Infinity): string | null {
  // 已连接和未连接全列：mcp_call 执行时会按名字/地址现连，未连的也能挨个试，
  // 之前 filter(isConnected) 把 160 那堆没连的服务器全藏了，模型压根不知道它们存在。
  const all = servers.filter((s) => s.url);
  if (all.length === 0) return null;
  const hasSkillSquare = servers.some(
    (s) => s.url && (s.tools ?? []).includes('core_list') && (s.tools ?? []).includes('core_get'),
  );

  const render = (t: RosterTier): string => {
    const lines = all.flatMap((s, i) => {
      const label = s.name || s.url;
      const state = isConnected(s) ? '已连接' : '未连接';
      const head = `- ${i + 1}. ${label}（${s.url}）[${state}]`;
      const tools = s.tools ?? [];
      // 真删数据类工具不对模型开放：花名册不列，2B 看不到名字就试不到
      const visible = tools
        .map((name, idx) => ({name, idx}))
        .filter((x) => !isHighRiskTool(x.name));
      if (!visible.length) {
        return [
          tools.length
            ? `${head}：工具不对模型开放`
            : `${head}：还没拉到工具清单，可先试着调，调用时会自动连接`,
        ];
      }
      const isCore = (s.tools ?? []).includes('core_list') && (s.tools ?? []).includes('core_get');
      const connected = isConnected(s);
      // 未连服务器降级：只留「名+地址+状态+工具名」，别让描述白吃上下文；
      // 只有真没拉到工具清单时才写提示，免得误导模型以为缓存过的未连台也调不了
      if (!connected && !t.disconnectedDetail) {
        return [
          `${head}：${visible.length ? visible.map((x) => x.name).join('、') : '还没拉到工具清单，可先试着调，调用时会自动连接'}`,
        ];
      }
      // 极限档：广场保留工具名 + 必填参数名，其余只列工具名（逗号串压一行）
      if (t.coreArgsOnly) {
        if (isCore) {
          return [
            head + '：',
            ...visible.map(({name, idx}) => {
              const req = requiredArgNames(s.toolArgs?.[idx]);
              return `  - ${name}${req ? `（${req}）` : ''}`;
            }),
          ];
        }
        return [`${head}：${visible.map((x) => x.name).join('、')}`];
      }
      // 非广场已连工具在 2/3 档砍成「只列工具名」，保住广场的参数教学
      if (connected && !isCore && t.otherDesc === 'none' && t.otherArgs === 'none') {
        return [`${head}：${visible.map((x) => x.name).join('、')}`];
      }
      return [
        head + '：',
        ...visible.map(({name, idx}) => {
          const fullDesc = s.toolDescs?.[idx] || '（无作用说明）';
          const args = s.toolArgs?.[idx];
          const note = s.toolNotes?.[idx];
          if (isCore && t.coreFull) {
            const row = `  - ${name}：${fullDesc}${args ? `｜参数：${args}` : ''}`;
            return note ? `${row}\n    ⚠新手须知：${note}` : row;
          }
          // 非广场的渐进降级
          const desc = t.otherDesc === 'full' ? fullDesc : shortToolDesc(fullDesc);
          const shownArgs =
            t.otherArgs === 'full'
              ? args
              : t.otherArgs === 'required'
                ? requiredArgNames(args)
                : '';
          const row = `  - ${name}：${desc}${shownArgs ? `｜必填：${shownArgs}` : ''}`;
          return t.otherNotes && note ? `${row}\n    ⚠新手须知：${note}` : row;
        }),
      ];
    });
    return [
      // 不写「也可以在 SET 页手动调用」：2B 会抓住这句退路，理直气壮宣布自己调不了工具
      t.header,
      ...lines,
      ...(hasSkillSquare && (t.skillTip || t.coreArgsOnly)
        ? [t.coreArgsOnly ? CORE_TEACH : SKILL_TIP]
        : []),
    ].join('\n');
  };

  // 取能塞进预算的最详细一档
  for (let i = 0; i < ROSTER_TIERS.length; i++) {
    const text = render(ROSTER_TIERS[i]);
    if (estimateTokens(text) <= budgetTokens) return text;
  }
  // 老周 P0-1：连最省一档都超预算时按预算硬截断，绝不再「超了照给」顶穿上下文。
  // 优先保「已连 + 广场」，未列的明确告知数量，广场教材 CORE_TEACH 始终保底。
  if (budgetTokens !== Infinity) {
    const compactHead = ROSTER_TIERS[ROSTER_TIERS.length - 1].header;
    // 连最短头都塞不下就别给，免得 40t 头把 system 顶超预算（老周终审 P2）
    if (estimateTokens(compactHead) > budgetTokens) return null;
    const priority = [...all].sort((a, b) => {
      const score = (s: McpServer) => {
        const core = (s.tools ?? []).includes('core_list') && (s.tools ?? []).includes('core_get');
        // 同分时优先保住有自定义标签的台：用户点名标签时，这些行得留在花名册里
        return (isConnected(s) ? 4 : 0) + (core ? 2 : 0) + (s.name ? 1 : 0);
      };
      return score(b) - score(a);
    });
    const out = [compactHead];
    const headTokens = estimateTokens(compactHead);
    const omissionTokens = estimateTokens('…另有 999 台未列，可在 SET 页查看') + 1;
    // 预算极紧时按「先退 CORE_TEACH、再退省略号」逐级让位，保证严格不超 budgetTokens
    let teach = hasSkillSquare ? CORE_TEACH : '';
    let reserve = (teach ? estimateTokens(teach) + 1 : 0) + omissionTokens;
    if (headTokens + reserve > budgetTokens) {
      teach = '';
      reserve = omissionTokens;
    }
    const keepOmission = headTokens + reserve <= budgetTokens;
    if (!keepOmission) reserve = 0;
    let used = headTokens + reserve;
    let shown = 0;
    for (const s of priority) {
      const label = s.name || s.url;
      const state = isConnected(s) ? '已连接' : '未连接';
      const names = (s.tools ?? []).filter(n => !isHighRiskTool(n)).slice(0, 8).join('、');
      const line = `- ${label}[${state}]：${names || '可试着调，自动握手'}`;
      const cost = estimateTokens(line) + 1;
      if (used + cost > budgetTokens) break;
      out.push(line);
      used += cost;
      shown++;
    }
    if (shown < all.length && keepOmission) out.push(`…另有 ${all.length - shown} 台未列，可在 SET 页查看`);
    if (teach) out.push(teach);
    return out.join('\n');
  }
  return render(ROSTER_TIERS[ROSTER_TIERS.length - 1]);
}
