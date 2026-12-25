/**
 * agent.ts —— 协议式工具调用（给没有原生 function calling 的本地 GGUF 用）
 * 参考 OpenHands CodeAct：模型输出动作 → 执行 → observation 回灌 → 再问模型，
 * 直到它给出最终答案（不再输出工具块）。iOS 沙盒里没有 shell，
 * 所以动作限定为：工作区文件读写 + 长期记忆 + MCP 工具。
 */
import RNFS from 'react-native-fs';

export type RiskLevel = 'low' | 'high';

export interface AgentTool {
  name: string;
  desc: string;
  descEn: string;
  params: string;
  risk: RiskLevel;
}

/** 内置工具清单。只读=自动执行；改动=弹确认（OpenHands 的低/高风险分级） */
export const AGENT_TOOLS: AgentTool[] = [
  {
    name: 'list_dir',
    desc: '列出工作区某个目录里的文件（只读）。path 省略=根目录',
    descEn: 'List files in a workspace folder (read-only). Omit path = root folder',
    params: '{"path":"docs"}',
    risk: 'low',
  },
  {
    name: 'read_file',
    desc: '读取工作区里一个文本文件的内容（只读）',
    descEn: 'Read a text file in the workspace (read-only)',
    params: '{"path":"notes.md"}',
    risk: 'low',
  },
  {
    name: 'add_memory',
    desc: '记住一条长期聊天记忆（不是运行内存，也不是文件），以后每次聊天自动带上',
    descEn: 'Remember a long-term chat fact (not RAM, not a file); included in every future chat',
    params: '{"text":"用户住在深圳"}',
    risk: 'low',
  },
  {
    name: 'write_file',
    desc: '在工作区里创建或覆盖一个文件',
    descEn: 'Create or overwrite a file in the workspace',
    params: '{"path":"a.txt","content":"文件内容"}',
    risk: 'high',
  },
  {
    name: 'delete_file',
    desc: '删除工作区里的一个文件（不可恢复）',
    descEn: 'Delete a file in the workspace (cannot be undone)',
    params: '{"path":"a.txt"}',
    risk: 'high',
  },
  {
    name: 'mcp_call',
    desc: '调用一个已连接的 MCP 工具，server 填花名册里的服务器名或地址，tool 填花名册里的真实工具名',
    descEn: 'Call a connected MCP tool; server = roster server name or address, tool = real tool name from the roster',
    params: '{"server":"服务器名或地址","tool":"工具名","args":{}}',
    risk: 'high',
  },
];

export interface ToolCall {
  name: string;
  args: Record<string, unknown>;
  raw: string;
}

export function toolRisk(name: string): RiskLevel {
  return AGENT_TOOLS.find(t => t.name === name)?.risk === 'high' ? 'high' : 'low';
}

export interface ParseOpts {
  /** 方言翻译专用：把「远程工具名当标签」翻成 mcp_call 时，按当前上下文解析唯一 server；返回 null 则不翻 */
  resolveRemoteServer?: (tool: string) => string | null;
}

const PARSE_RESERVED_TAGS = new Set([
  'tool', 'think', 'answer', 'list_dir', 'read_file', 'add_memory',
]);

/**
 * 方言翻译（只翻译、不替模型做决定）：1.8B 有时把远程工具名直接当标签喊出来，
 * 如 <core_get>{"id":"..."}</core_get> 或 <mcp_call>{"name":"core_get","args":{...}}</mcp_call>。
 * 它已明确要调哪个工具、传什么参数，这里只把协议壳补成 mcp_call；
 * 必须上下文能唯一确定 server，且整条回复只出现一个方言块，否则一律不翻。
 */
function parseDialectToolCall(
  s: string,
  resolveRemoteServer: (tool: string) => string | null,
): ToolCall | null {
  const tagRe = /<([a-z][a-z0-9_]{2,})\s*>/gi;
  let tag: RegExpExecArray | null;
  let found: ToolCall | null = null;
  let hits = 0;
  while ((tag = tagRe.exec(s)) !== null) {
    const label = tag[1].toLowerCase();
    if (PARSE_RESERVED_TAGS.has(label)) continue;
    const after = s.slice(tag.index + tag[0].length);
    const brace = after.indexOf('{');
    if (brace < 0 || brace > 40) continue;
    if (/[^\s]/.test(after.slice(0, brace))) continue;
    let depth = 0;
    let inStr = false;
    let esc = false;
    let end = -1;
    for (let i = brace; i < after.length; i++) {
      const ch = after[i];
      if (inStr) {
        if (esc) esc = false;
        else if (ch === '\\') esc = true;
        else if (ch === '"') inStr = false;
        continue;
      }
      if (ch === '"') inStr = true;
      else if (ch === '{') depth++;
      else if (ch === '}') {
        depth--;
        if (depth === 0) {
          end = i + 1;
          break;
        }
      }
    }
    if (end < 0) continue;
    const close = after.slice(end).match(new RegExp(`^\\s*<\\/${label}\\s*>`, 'i'));
    if (!close) continue;
    const rawJson = after.slice(brace, end);
    if (rawJson.includes('demo_id_NOT_REAL')) continue;
    let obj: unknown;
    try {
      obj = JSON.parse(rawJson);
    } catch {
      continue;
    }
    if (!obj || typeof obj !== 'object' || Array.isArray(obj)) continue;
    const rec = obj as Record<string, unknown>;
    let remoteTool = label;
    let remoteArgs: Record<string, unknown>;
    if (typeof rec.name === 'string' && rec.name !== label) {
      remoteTool = rec.name;
      remoteArgs = rec.args && typeof rec.args === 'object' && !Array.isArray(rec.args)
        ? (rec.args as Record<string, unknown>) : {};
    } else if (label === 'mcp_call' && typeof rec.tool === 'string') {
      remoteTool = rec.tool;
      remoteArgs = rec.args && typeof rec.args === 'object' && !Array.isArray(rec.args)
        ? (rec.args as Record<string, unknown>) : {};
    } else {
      remoteArgs = rec;
    }
    if (
      !/^[a-z][a-z0-9_]*$/i.test(remoteTool) ||
      remoteTool.toLowerCase() === 'mcp_call' ||
      PARSE_RESERVED_TAGS.has(remoteTool.toLowerCase()) ||
      AGENT_TOOLS.some(t => t.name === remoteTool)
    ) continue;
    const server = resolveRemoteServer(remoteTool);
    if (!server) continue;
    hits++;
    found = {
      name: 'mcp_call',
      args: {server, tool: remoteTool, args: remoteArgs},
      raw: tag[0] + after.slice(0, end + close[0].length),
    };
    tagRe.lastIndex = tag.index + tag[0].length + brace + end + close[0].length;
  }
  return hits === 1 ? found : null;
}

/**
 * 工具调用解析（agent 循环用）：允许正文里夹带一个 <tool> 块，前后可以有正文。
 * 2026-12-23 放宽：原来要求整条回复"只"是一个 <tool> 块，2B 一带「我来调用一下」
 * 就被当成最终答案，根本进不了 agent 循环；现在只认 JSON 合法、name/args 齐全的块。
 * 老周 P1：放宽后若取"最后一个"块，2B 背书复述整张工具清单（多个示例块）会被当真调用，
 * 甚至静默写入 add_memory。协议本来就一次只调一个工具，所以合法块 >1 直接判 null，
 * 让复述落在"最终答案"分支、不进执行。recentCalls 去重照旧，防同一块连发。
 */
export function parseStrictToolCall(text: string, opts?: ParseOpts): ToolCall | null {
  let s = text.trim();
  // 老周 P2-B：放行第一发后，整表复述【可用工具】清单（`- <name>： <tool>...` 行）会误执行第一行，
  // 甚至静默写记忆；这类整表复述一律不认，要调就自己单独写一个工具块。
  if (/【可用工具】|\[AVAILABLE TOOLS\]|(?:^|\n)[ \t]*-\s*\w+\s*[:：]\s*<tool>/i.test(s)) return null;
  // 思考型模型可能先吐 <think>...</think> 再吐工具块，或只吐 </think> 闭标签
  s = s.replace(/^\s*<think>[\s\S]*?<\/think>\s*/i, '');
  s = s.replace(/^\s*<\/think>\s*/i, '');
  // Qwen3.5 常连 <think> 开标签都漏，直接「思考文本</think><tool>...</tool>」；
  // 只剥工具块之前那个孤立闭标签，别误伤 <tool> JSON 内部的文本
  const low = s.toLowerCase();
  const ci = low.indexOf('</think>');
  const ti = low.indexOf('<tool>');
  if (ci >= 0 && (ti < 0 || ci < ti)) {
    s = s.slice(ci + '</think>'.length).trim();
  }
  let found: ToolCall | null = null;
  let validCount = 0;
  const re = /<tool>\s*([\s\S]*?)\s*<\/tool>/gi;
  let m: RegExpExecArray | null;
  while ((m = re.exec(s)) !== null) {
    try {
      const obj = JSON.parse(m[1]);
      if (obj && typeof obj.name === 'string' && obj.args && typeof obj.args === 'object') {
        validCount++;
        if (!found) found = {name: obj.name, args: obj.args, raw: m[0]};
      }
    } catch {
      // 非法 JSON 不认，继续看后面有没有合法的
    }
  }
  // ABC 案：<tool> 标签与 id 都对了，唯独 name 填了远程工具名（如 core_get）而非 mcp_call。
  // 只翻译协议壳：远程工具名挪进 args.tool、args 原样、server 按上下文唯一解析；
  // 解析不出就保持原样交给执行器报错，绝不猜 server。
  const first = found;
  if (first && opts?.resolveRemoteServer && !AGENT_TOOLS.some(t => t.name === first.name)) {
    const server = opts.resolveRemoteServer(first.name);
    if (server && !first.raw.includes('demo_id_NOT_REAL')) {
      found = {
        name: 'mcp_call',
        args: {server, tool: first.name, args: first.args},
        raw: first.raw,
      };
    }
  }
  // 真机 2026-12-23：2B 想一次探多个远程服务器会吐多个 <tool> 块，
  // 旧版「多块=复述」全砍导致工具零执行、气泡还挂假「🔧 工具调用」牌。
  // 现在放行第一个合法块，其余靠 OBSERVATION 回灌后多步推进；复述样例仍由 agent 循环的真实样例刹车拦住。
  if (found) return found;
  // 老周 P1 加固：2B 偶尔把工具调用裹进自造的 <answer> 当正文吐出来，导致工具根本不执行。
  // 只在没有合法 <tool> 块、且文本确实出现 <answer> 时兜底：仅扫 <answer> 区间（含未闭合到结尾），
  // 按花括号平衡取完整 JSON（支持多行），前缀只允许行首空白或「助手：/Assistant:」，
  // 且 name 必须是真工具名、恰好一个才认；复述「真实样例/Real example」一律不执行。
  const answerOpenRe = /(?:^|\n)[ \t]*<answer>[ \t]*(?:\r?\n)?[ \t]*/i;
  if (
    validCount === 0 &&
    answerOpenRe.test(s) &&
    !/真实样例[:：（]|Real example\s*[:：(]/i.test(s)
  ) {
    const arRe = /(?:^|\n)[ \t]*<answer>[ \t]*(?:\r?\n)?[ \t]*([\s\S]*?)(?:<\/answer>|$)/gi;
    let ar: RegExpExecArray | null;
    let answerCalls = 0;
    let answerFound: ToolCall | null = null;
    while ((ar = arRe.exec(s)) !== null) {
      const inner = ar[1];
      if (/真实样例[:：（]|Real example\s*[:：(]/i.test(inner)) return null;
      const objRe = /\{/g;
      let om: RegExpExecArray | null;
      while ((om = objRe.exec(inner)) !== null) {
        const from = om.index;
        const linePrefix = inner.slice(inner.lastIndexOf('\n', from - 1) + 1, from);
        if (!/^\s*(?:(?:助手|Assistant)\s*[:：]\s*)?$/i.test(linePrefix)) continue;
        let depth = 0;
        let inStr = false;
        let esc = false;
        let end = -1;
        for (let i = from; i < inner.length; i++) {
          const ch = inner[i];
          if (inStr) {
            if (esc) esc = false;
            else if (ch === '\\') esc = true;
            else if (ch === '"') inStr = false;
            continue;
          }
          if (ch === '"') inStr = true;
          else if (ch === '{') depth++;
          else if (ch === '}') {
            depth--;
            if (depth === 0) {
              end = i + 1;
              break;
            }
          }
        }
        if (end < 0) continue;
        objRe.lastIndex = end;
        const rawJson = inner.slice(from, end);
        try {
          const obj = JSON.parse(rawJson);
          if (
            obj &&
            typeof obj.name === 'string' &&
            AGENT_TOOLS.some(t => t.name === obj.name) &&
            obj.args &&
            typeof obj.args === 'object'
          ) {
            answerCalls++;
            answerFound = {name: obj.name, args: obj.args, raw: rawJson};
          }
        } catch {
          // 不是工具 JSON，跳过
        }
      }
    }
    if (answerCalls === 1 && answerFound) return answerFound;
  }
  // AB 案：2B 自造 <core_get> / <mcp_call> 标签时，只做协议壳翻译，不改意图、不补调用。
  // 样例复述与整表复述已被前面的刹车挡掉，这里再守一道「不含样例标记」。
  if (
    opts?.resolveRemoteServer &&
    validCount === 0 &&
    !/真实样例[:：（]|Real example\s*[:：(]/i.test(s)
  ) {
    return parseDialectToolCall(s, opts.resolveRemoteServer);
  }
  return null;
}

/**
 * 检测小模型卡进「复述规则 / 车轱辘话」死循环（流式阶段就刹住，别刷满 2048 token 把手机撑卡退）。
 * 2B 模型换词背书时字面不重复，所以除了整句/28字片段重复，还按「规则背书密度」和
 * agent 单步长度兜底；只在 agent 模式下启用，普通聊天不误伤。
 */
export function isRepetitiveLoop(text: string): boolean {
  const tail = text.slice(-900);
  if (tail.length >= 150) {
    const sentences = tail
      .split(/[。！？!?\n；;]+/)
      .map((s) => s.replace(/\s+/g, '').trim())
      .filter((s) => s.length >= 14);
    const counts = new Map<string, number>();
    for (const s of sentences) {
      const n = (counts.get(s) ?? 0) + 1;
      if (n >= 3) return true;
      counts.set(s, n);
    }
    const norm = tail.replace(/\s+/g, '');
    const grams = new Map<string, number>();
    for (let i = 0; i + 28 <= norm.length; i += 8) {
      const g = norm.slice(i, i + 28);
      const n = (grams.get(g) ?? 0) + 1;
      if (n >= 3) return true;
      grams.set(g, n);
    }
  }
  // 换词背书：满嘴「根据规则 / 我需要调用 / 规则说」却迟迟不吐工具块
  // 别把「但根据」「根据规则」这种重叠词重复计数，单句正常提规则不能误刹
  const recites = (
    text.match(
      // 2026-12-23 真机实锤的新台词：2B 脑补规则时会换词（「根据设定」「除非用户明确」），
      // 老词表全漏；这些短语正常答复里不会出现，误刹风险低
      /根据规则|按照规则|规则要求|规则说|不能复述规则|我需要调用|我应该(先)?调用|不能有其他内容|根据设定|不能主动调用|除非用户明确|被指令限制/g,
    ) || []
  ).length;
  if (recites >= 4) return true;
  // agent 单步硬上限：带背书味又写了 700 字还没给工具块，基本已经卡死
  if (text.length >= 700 && recites >= 2 && !/<tool>/i.test(text)) return true;
  return false;
}

/** 是不是在「背规则 / 脑内小剧场」，而不是在给用户说话或输出工具块 */
export function looksLikeRuleRecitation(text: string): boolean {
  // 英文特征对齐 buildAgentPrompt 的真实字面串（别用「only use MCP tools」这种会误杀正常回答的宽泛措辞）
  // 老周 P1：只收窄到整句 prompt 字面串，不收裸短语（「等待工具返回结果」「真实样例」
  // 这类词可能正常出现在最终答案里，误折就把用户看得见的答复藏进 <think> 了）
  return /根据规则|按照规则|但根据|规则要求|不能有其他内容|我应该先调用|我需要调用|先调用\s*(list_dir|read_file|mcp_call)|根据(上面|当前)的(规则|示例)|需要工具时，只输出一行|照抄下面示例|输出 <tool> 就是立刻执行工具，不是举例|不要写「等待工具返回结果」|真实样例[:：]|真实样例（|现在照着做：需要工具就只输出一行|要调 MCP 工具，按四步来|每个都是远程 MCP 服务器|从那一行一字不差抄下服务器名|用户用标签或简称点名时|标签就是服务器名|A label\/short name IS the server name|调用 MCP 工具也照这样写|调用只写 <tool>|I need to follow the (tool usage mode|instruction|rule)|To use a tool, output ONE line|To call an MCP tool, follow 4 steps|every entry there is a remote MCP server|copy that server name \(or address\) and real remote tool name verbatim|copy an example below|For normal chat, answer directly with NO <tool>|results arrive as OBSERVATION|Outputting <tool> EXECUTES the tool right now|Never write "waiting for tool result"|Real example[:：]|Real example \(|copy server and tool verbatim from the list|Tool calls ONLY inside <tool>/i.test(
    text,
  );
}

/**
 * 给模型看的 agent 协议 system prompt（只在 agent 模式下注入）。
 * lang 按模型语种择一：只喂一种语言，避免双语把小模型的上下文水位顶爆。
 * 结构是给 2B 小模型用的：第一行就是可照抄的示例，元规则压到最短，
 * 别给它「下面是完整规则，请逐条照做」这种诱发背书复述的开口。
 * 2026-12-23：每个工具压成「名字 + 一行示例」的填空格式；风险分级由 UI 弹窗兜底，
 * 不写进 prompt 给小模型背书，省下的 token 留给对话和 OBSERVATION。
 * 2026-12-23 二次：真机 2B 把「规则 + 示例清单」当说明书嚼，自编「等待工具返回结果」
 * 却一次 <tool> 都不吐。改成一轮完整对话 few-shot（提问→<tool>→OBSERVATION→回答），
 * 让它看见「输出这行就是在动手」，而不是把协议当文档复述。
 * 2026-12-23 三次：真机 2B 对着 MCP 花名册只念工具名（list_conversations / openhands_status）
 * 不包进 mcp_call。补一条 mcp_call 照抄样例；样例起初用占位符，免得复述样例时误调真工具。
 * 2026-12-23 四次：空 args:{} 对 2B 太抽象，看不懂「三格套娃」。改成从已连花名册动态拼真
 * server/tool 样例（无参 + 带参各一条，自动带作用与参数名解释），没连 MCP 才退回占位样例。
 * 2026-12-23 五次：花名册补每个工具的一句话作用，prompt 改四步保姆级；不拦模型自编 OBSERVATION，
 * 让它自己把话说完（2B 本来就懵，别再给它上警棍）。
 */
export interface McpExample {
  server: string;
  tool: string;
  desc?: string; // 这工具的作用，和花名册一致，让样例自己解释「为什么挑它」
  args?: Record<string, unknown>;
}

export function buildAgentPrompt(opts: {
  workspace: string | null;
  maxSteps?: number; // 不传就没有硬步数上限，让模型研究到自己收尾（靠复读/同调用/连错刹车）
  lang?: 'zh' | 'en';
  mcpExamples?: McpExample[];
}): string {
  const en = opts.lang === 'en';
  // 只给 add_memory 附一句歧义澄清：2048 档 system 预算紧，把 6 条 desc 全端上桌会挤掉 MCP 花名册（老周 P1）
  const toolLines = AGENT_TOOLS.map(t => {
    const note =
      t.name === 'add_memory'
        ? en
          ? ' — chat memory, not RAM or a file'
          : '（聊天记忆，不是运行内存或文件）'
        : '';
    return `- ${t.name}${note}： <tool>{"name":"${t.name}","args":${t.params}}</tool>`;
  });
  // 动态真样例：从全部服务器挑（已连未连都算），让 2B 亲眼看见 server / tool / args 三格怎么填。
  // 不给带假 id 的「对话体两步范本」：1.8B 会把样例里的 demo_id_NOT_REAL 当成真实历史抄下去。
  const mcpExampleLines = (opts.mcpExamples ?? []).slice(0, 5).flatMap(ex => {
    const inner = JSON.stringify({
      name: 'mcp_call',
      args: {server: ex.server, tool: ex.tool, args: ex.args ?? {}},
    });
    const keys = ex.args ? Object.keys(ex.args).join('、') : '';
    const why = ex.desc ? `${ex.desc}；` : '';
    return en
      ? [
          `Real example (${ex.tool}: ${why}${keys ? `needs ${keys}` : 'takes no arguments, so args is {}'}):`,
          `Assistant: <tool>${inner}</tool>`,
          'User: OBSERVATION:\n[mcp_call] 成功\n(real result)',
        ]
      : [
          `真实样例（${ex.tool} 的作用：${why}${keys ? `要 ${keys} 参数` : '不要参数，args 填 {}'}）：`,
          `助手：<tool>${inner}</tool>`,
          '用户：OBSERVATION:\n[mcp_call] 成功\n(真实返回)',
        ];
  });
  const mcpGuide = en
    ? [
        'To call a remote tool, use ONE shape: copy the server name (label or address) and real tool name verbatim from the list, then emit a <tool> block whose name is ALWAYS mcp_call and whose args has three fields — server = copied server, tool = copied remote tool name, args = that tool\'s own arguments ({} if none). A remote tool name goes ONLY in args.tool — never as a tag of its own and never as the <tool> name. Probe with a listing tool when unsure; emit ONE <tool> block at a time and wait for OBSERVATION. list_dir/read_file are local-file tools only — never pass a server address or URL to them.',
        'A label/short name IS the server name: find that line in the list and copy its label or address as server; never guess an unlisted one.',
        'Tool calls ONLY inside <tool>{...}</tool>; normal answers speak directly, with no wrapper tags or JSON prose.',
        ...(mcpExampleLines.length
          ? mcpExampleLines
          : [
              'Assistant: <tool>{"name":"mcp_call","args":{"server":"ExampleServer","tool":"example_tool","args":{}}}</tool>',
              'User: OBSERVATION:\n[mcp_call] 成功\n(real result)',
            ]),
      ]
    : [
        '调远程工具只有一种写法：从上面的清单一字不差抄下服务器名（标签或地址）和真实工具名，发一个 <tool> 块，其中 name 永远只能是 mcp_call，args 里放三格——server=抄来的服务器名、tool=抄来的远程工具名、args=那个工具自己的参数（不要参数填 {}）；远程工具名只能放在 args.tool，绝不能自造标签、也不能当 <tool> 的 name 写；不确定就先调清单里的列表工具探，一次只发一个 <tool> 块，收到 OBSERVATION 再调下一步。list_dir / read_file 只管本机文件，别拿它们去读服务器地址或 URL。',
        '用户用标签或简称点名时，标签就是服务器名：在清单里找对应那行，server 抄它的标签或地址；找不到别硬猜。',
        '调用只写 <tool>{...}</tool>；普通回答直接说话，别套壳、别把工具 JSON 当正文。',
        ...(mcpExampleLines.length
          ? mcpExampleLines
          : [
              '助手：<tool>{"name":"mcp_call","args":{"server":"服务器名","tool":"工具名","args":{}}}</tool>',
              '用户：OBSERVATION:\n[mcp_call] 成功\n(真实返回)',
            ]),
      ];
  const lines = en
    ? [
        '## TOOL MODE (ON)',
        'Outputting <tool> EXECUTES the tool right now — it is not an example. Never write "waiting for tool result".',
        'Real example:',
        'Assistant: <tool>{"name":"list_dir","args":{"path":""}}</tool>',
        'User: OBSERVATION:\n[list_dir] 成功\n[文件] a.txt (1KB)',
        ...mcpGuide,
        'Now do the same: when a tool is needed, output ONE <tool> line; after OBSERVATION, call the next tool or give the final answer.',
        'For normal chat, answer directly with NO <tool> block.',
        `${opts.maxSteps != null ? `At most ${opts.maxSteps} tool calls. ` : ''}Only speak from what OBSERVATION actually returned; never make up results.`,
        '',
        '[AVAILABLE TOOLS]',
        ...toolLines,
        '',
        opts.workspace
          ? `Workspace: "${opts.workspace}". Paths are relative to it; no "..".`
          : 'No workspace bound (chat only). File tools disabled; add_memory and MCP tools available.',
      ]
    : [
        '## 工具调用模式（已开启）',
        '输出 <tool> 就是立刻执行工具，不是举例；不要写「等待工具返回结果」之类的话。',
        '真实样例：',
        '助手：<tool>{"name":"list_dir","args":{"path":""}}</tool>',
        '用户：OBSERVATION:\n[list_dir] 成功\n[文件] a.txt (1KB)',
        ...mcpGuide,
        '现在照着做：需要工具就只输出一行 <tool>；收到 OBSERVATION 后再调下一步或直接给最终答案。',
        '普通聊天直接回答，不写 <tool>。',
        `${opts.maxSteps != null ? `最多连续调 ${opts.maxSteps} 步；` : ''}只按 OBSERVATION 真实返回的内容说话，不要编造结果。`,
        '',
        '【可用工具】',
        ...toolLines,
        '',
        opts.workspace
          ? `当前工作区：「${opts.workspace}」。路径相对它，别往外面走。`
          : '当前没有绑定工作区（纯聊天）。文件工具不可用；可以调 add_memory 和 MCP 工具。',
      ];
  return lines.join('\n');
}

export interface AgentExecCtx {
  workspaceRoot: string | null;
  addMemory: (text: string) => Promise<void>;
  mcpCall: (
    server: string,
    tool: string,
    args: Record<string, unknown>,
  ) => Promise<string>;
}

export interface ExecResult {
  ok: boolean;
  text: string;
}

function safePath(root: string, rel: unknown): string {
  const p = typeof rel === 'string' ? rel : '';
  if (!p || p.includes('..')) {
    throw new Error('路径不合法：不能为空或包含 ..（禁止逃出工作区）');
  }
  const full = `${root}/${p.replace(/^\/+/, '')}`;
  if (!full.startsWith(root + '/')) throw new Error('路径越界');
  return full;
}

/** 执行一个工具调用，永远返回结果而不是抛异常（报错作为 observation 回灌） */
export async function execToolCall(
  call: ToolCall,
  ctx: AgentExecCtx,
): Promise<ExecResult> {
  try {
    switch (call.name) {
      case 'list_dir': {
        if (!ctx.workspaceRoot) return {ok: false, text: '没绑定工作区，列不了目录'};
        const rel = typeof call.args.path === 'string' ? call.args.path : '';
        const dir = rel ? safePath(ctx.workspaceRoot, rel) : ctx.workspaceRoot;
        const items = await RNFS.readDir(dir);
        const list = items
          .map(
            i =>
              `${i.isDirectory() ? '[目录]' : '[文件]'} ${i.name}${
                i.isDirectory() ? '' : ` (${Math.max(1, Math.round(i.size / 1024))}KB)`
              }`,
          )
          .join('\n');
        return {ok: true, text: list || '(空目录)'};
      }
      case 'read_file': {
        if (!ctx.workspaceRoot) return {ok: false, text: '没绑定工作区，读不了文件'};
        const p = safePath(ctx.workspaceRoot, call.args.path);
        const txt = await RNFS.readFile(p, 'utf8');
        const clipped =
          txt.length > 20000 ? txt.slice(0, 20000) + '\n…(内容过长已截断)' : txt;
        return {ok: true, text: clipped || '(空文件)'};
      }
      case 'write_file': {
        if (!ctx.workspaceRoot) return {ok: false, text: '没绑定工作区，写不了文件'};
        const p = safePath(ctx.workspaceRoot, call.args.path);
        const content = typeof call.args.content === 'string' ? call.args.content : '';
        const parent = p.slice(0, p.lastIndexOf('/'));
        if (parent && parent !== ctx.workspaceRoot) {
          try {
            await RNFS.mkdir(parent);
          } catch {
            // 目录可能已存在，忽略
          }
        }
        await RNFS.writeFile(p, content, 'utf8');
        return {ok: true, text: `已写入 ${String(call.args.path)}（${content.length} 字符）`};
      }
      case 'delete_file': {
        if (!ctx.workspaceRoot) return {ok: false, text: '没绑定工作区，删不了文件'};
        const p = safePath(ctx.workspaceRoot, call.args.path);
        await RNFS.unlink(p);
        return {ok: true, text: `已删除 ${String(call.args.path)}`};
      }
      case 'add_memory': {
        const text = typeof call.args.text === 'string' ? call.args.text.trim() : '';
        if (!text) return {ok: false, text: '记忆内容不能为空'};
        await ctx.addMemory(text);
        return {ok: true, text: `已记住：${text}`};
      }
      case 'mcp_call': {
        const server = typeof call.args.server === 'string' ? call.args.server : '';
        const tool = typeof call.args.tool === 'string' ? call.args.tool : '';
        if (!server || !tool) {
          return {
            ok: false,
            text: 'mcp_call 需要 server 和 tool：两者都从上面的 MCP 服务器清单里一字不差抄；不知道那边有啥就先调清单里的列表工具探。',
          };
        }
        const args =
          call.args.args && typeof call.args.args === 'object'
            ? (call.args.args as Record<string, unknown>)
            : {};
        const text = await ctx.mcpCall(server, tool, args);
        return {ok: true, text};
      }
      default:
        return {
          ok: false,
          text: `不认识的工具「${call.name}」。可用：${AGENT_TOOLS.map(t => t.name).join('、')}。要调 MCP 工具请改用 mcp_call，server 和 tool 都从上面的 MCP 服务器清单里一字不差抄。`,
        };
    }
  } catch (e) {
    return {ok: false, text: `执行失败：${e instanceof Error ? e.message : String(e)}`};
  }
}

/** 观察呈现：JSON 清单（裸数组或包在对象里的数组）摊成「- id=... | 字段=值」，把 id 摆到行首给模型抄，不动任何执行逻辑 */
function renderListBody(body: string): string {
  const s = body.trim();
  if (!s.startsWith('[') && !s.startsWith('{')) return body;
  let parsed: unknown;
  try {
    parsed = JSON.parse(s);
  } catch {
    return body;
  }
  let list: unknown = parsed;
  if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
    const obj = parsed as Record<string, unknown>;
    // 详情特征（content / text / body）：这是某一条的正文，不是清单，别把正文吞了
    if (['content', 'text', 'body'].some(k => typeof obj[k] === 'string')) return body;
    // 不写死字段名：找外层对象里第一个「每项都带 id」的数组（如 items / posts / list）
    list = Object.values(obj).find(
      v =>
        Array.isArray(v) &&
        v.length > 0 &&
        v.every(x => x && typeof x === 'object' && ('id' in x || 'ID' in x)),
    );
    if (!Array.isArray(list)) return body;
  }
  if (!Array.isArray(list) || !list.length) return body;
  const items = list.filter((x): x is Record<string, unknown> => !!x && typeof x === 'object');
  if (items.length !== list.length || !items.every(x => 'id' in x || 'ID' in x)) return body;
  const lines = items.map(item => {
    const id = String(item.id ?? item.ID).replace(/\s+/g, ' ');
    const rest = Object.entries(item)
      .filter(([k]) => k !== 'id' && k !== 'ID')
      .slice(0, 3)
      .map(([k, v]) => {
        const raw = typeof v === 'string' ? v : JSON.stringify(v) ?? '';
        return `${k}=${raw.replace(/\s+/g, ' ').slice(0, 60)}`;
      })
      .join(' | ');
    return `- id=${id}${rest ? ` | ${rest}` : ''}`;
  });
  return `本页 ${lines.length} 条：\n${lines.join('\n')}`;
}

/** observation 消息格式——回灌给模型看的结果（截断防单条超长输出撑爆 KV 与内存） */
export function formatObservation(call: ToolCall, res: ExecResult): string {
  // 2048 上下文里 system 占掉几百 token，单条结果压到 1200 字符以内，
  // 才不会把同轮的 <tool> 调用块挤出窗口、留下孤立的 OBSERVATION
  const MAX_OBS = 1200;
  // core_get 是详情，绝不按清单改写（即使详情里带 comments 之类数组）
  const renderedTool = typeof call.args?.tool === 'string' ? call.args.tool : '';
  const rendered =
    res.ok && renderedTool !== 'core_get' ? renderListBody(res.text) : res.text;
  const body =
    rendered.length > MAX_OBS
      ? rendered.slice(0, MAX_OBS) + '\n…(结果过长已截断)'
      : rendered;
  return `OBSERVATION:\n[${call.name}] ${res.ok ? '成功' : '失败'}\n${body}`;
}
