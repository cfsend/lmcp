/**
 * lmcp —— 本地模型 + MCP 的极简壳子
 * 三个页：Chat（本地模型流式聊天）/ Models（下载·加载·切换）/ MCP（远程工具）
 * 没有云端 API，没有第三方，脑子全在手机里
 */
import React, {useCallback, useEffect, useRef, useState} from 'react';
import {
  ActivityIndicator,
  Alert,
  Animated,
  AppState,
  FlatList,
  Image,
  Keyboard,
  KeyboardAvoidingView,
  PanResponder,
  Platform,
  Pressable,
  ScrollView,
  StatusBar,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import {SafeAreaProvider, SafeAreaView, useSafeAreaInsets} from 'react-native-safe-area-context';
import AsyncStorage from '@react-native-async-storage/async-storage';
import RNFS from 'react-native-fs';
import {
  downloadModel,
  deleteModel,
  estimateTokens,
  listModels,
  loadModel,
  unloadModel,
  generate,
  getLoaded,
  isLoading,
  isVisionEnabled,
  setAbortGenerationHook,
  rescanModels,
  restoreLastModel,
  isCtx4096Enabled,
  setCtx4096Enabled,
  cancelDownload,
  DownloadCancelledError,
  type ChatMessage,
  type ModelRecord,
} from './src/llm';
import {
  getProxy,
  nativeHttpRequest,
  setProxy,
  syncProxyOnBoot,
  type ProxyConfig,
} from './src/proxy';
import {
  addServer,
  buildMcpRoster,
  callTool,
  connectCoreServer,
  connectServer,
  CORE_MCP_URL,
  ensureCoreServer,
  isConnected,
  isHighRiskTool,
  listServers,
  listTools,
  removeServer,
  setServerConnected,
  setServerAutoRetry,
  toolArgsOf,
  toolDescsOf,
  toolHintsOf,
  toolNotesOf,
  updateServerTools,
  type McpServer,
  type McpTool,
} from './src/mcp';
import {getDeviceTier, isSupportedModel, type DeviceTier} from './src/device';
import {
  addMemory,
  buildMemoryPrompt,
  clearMemories,
  listMemories,
  removeMemory,
} from './src/memory';
import {buildReviewPrompt} from './src/review';
import {
  loadSessions,
  upsertSession,
  removeSession,
  sortSessions,
  setPinnedSession,
  type ChatSession,
} from './src/sessions';
import {exportBackup, importBackup, importBackupFromUrl} from './src/backup';
import {
  buildAgentPrompt,
  execToolCall,
  formatObservation,
  isRepetitiveLoop,
  looksLikeRuleRecitation,
  parseStrictToolCall,
  toolRisk,
  type McpExample,
} from './src/agent';
import {flushLogs, installLogHandler, logError, logInfo, logWarn} from './src/log';
import {
  pickCamera,
  pickLibrary,
  pickFile,
  mediaParts,
  buildAttachmentNote,
  attachmentTextLimit,
  removeAttachmentFile,
  openMediaAttachment,
  warnOpenFailure,
  cleanupOldMedia,
  type MediaAttachment,
} from './src/media';

type Tab = 'chat' | 'models' | 'mcp';

interface Bubble {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  attachments?: MediaAttachment[]; // 随消息落库，重开会话照样能点开放大
}

// 2026-12-23 老板拍板去掉 5 步硬上限：模型研究/取证时别被硬砍，靠现有刹车收尾
// （复读圈 isRepetitiveLoop / 同一调用连发 2 次 / 同一错误连撞 3 次 / 用户点停止 / trimHistoryTokens 控 KV）
const MAX_HISTORY_MSGS = 12; // 只带最近 12 条（6 轮）进模型，长会话不给 KV 和内存添堵

const C = {
  bg: '#111318',
  panel: '#1a1d24',
  panel2: '#22262f',
  text: '#e8eaf0',
  dim: '#8b90a0',
  accent: '#ff6a3d', // OpenHands 系橙红主色
  ok: '#3fbf7f',
  warn: '#e0a13f',
  danger: '#e05b5b',
  line: '#2a2e38',
};

// 常用小模型预设（4GB 内存档位，全部免登录直链，已验证存在）
// 域名在运行时按「国内/国外」源设置动态替换
const HF_HOST_GLOBAL = 'https://huggingface.co';
const HF_HOST_CN = 'https://hf-mirror.com';

type PresetTag = '官方' | '破甲' | '越狱' | '思维链';

interface Preset {
  name: string;
  tags: PresetTag[];
  url: string;
  sizeBytes: number;
  /** 一句话卖点/来路（详情窗展示，没有就自动生成通用信息） */
  desc?: string;
}

// GB → 字节
const GB = 1024 ** 3;

/**
 * 预设模型库（2026-12 全部经 hf-mirror API 核实过文件名与大小）。
 * 标签写清楚：官方=原版带安全对齐；破甲=abliterated 去除拒答；越狱=uncensored 彻底去除对齐；思维链=先输出思考过程。
 * 渲染时按机型内存过滤：超过本机档位上限的预设直接不显示（老手机看不见跑不动的）。
 */
const PRESETS: Preset[] = [
  // ===== 精选：全部经老周「四层审查 + 工具取证」流程筛选，实测 HF 直链与字节数 =====
  // 2026-12-23 按老板拍板收敛：只留能撑住多步工具调用 + 指令遵循 + 代码知识 + 中文的档位，
  // 半能档（Granite / xLAM / Phi / Hermes / Ministral / SmolLM3）和 2B 及以下全家桶全部清掉。
  // 4B 档均 >1.4GiB，llm.ts 会自动把 nCtx 压到 2048；审查 md 本身约 552 token，别指望塞大文件。
  // 混元 1.8B Q4_K_M 是唯一 <1.4GiB 的，能保住 3072 上下文，老周读代码时比 4B 宽裕。
  // ===== 官方组（带安全对齐，老周审查首选）——渲染时按体积从大到小 =====
  {
    name: 'Qwen3-4B-Thinking-2507 官方（Q3_K_S）',
    tags: ['官方', '思维链'],
    url: `${HF_HOST_GLOBAL}/unsloth/Qwen3-4B-Thinking-2507-GGUF/resolve/main/Qwen3-4B-Thinking-2507-Q3_K_S.gguf`,
    sizeBytes: Math.round(1.89 * GB),
    desc: '老周上身首选的质量档：推理 + 工具调用在 ≤2GB 里最强，最能守住「先取证再判断、不确定标待确认」；1.89GB 卡在 4GB 机上限，2048 上下文下思考会挤占预算',
  },
  {
    name: 'Qwen3.5-4B 官方（UD-IQ2_M）',
    tags: ['官方', '思维链'],
    url: `${HF_HOST_GLOBAL}/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-UD-IQ2_M.gguf`,
    sizeBytes: Math.round(1.76 * GB),
    desc: '新架构 4B：中文和指令遵循最强，工具调用中上；1.76GB 贴 4GB 机内存线，内置 qwen3_5 模板需真机确认 llama.rn 认不认',
  },
  {
    name: 'Qwen3-4B-Thinking-2507 官方（UD-IQ2_M）',
    tags: ['官方', '思维链'],
    url: `${HF_HOST_GLOBAL}/unsloth/Qwen3-4B-Thinking-2507-GGUF/resolve/main/Qwen3-4B-Thinking-2507-UD-IQ2_M.gguf`,
    sizeBytes: Math.round(1.53 * GB),
    desc: '老周上身首选的轻量档：1.53GB 省内存，思考 + 工具调用仍是一档；2-bit 反量化偏慢，2048 上下文里 <think> 可能把预算吃光，真机先验「会不会先调 read_file 再说话」',
  },
  {
    name: 'Qwen3-4B-Instruct-2507 官方（Q3_K_S）',
    tags: ['官方'],
    url: `${HF_HOST_GLOBAL}/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q3_K_S.gguf`,
    sizeBytes: Math.round(1.89 * GB),
    desc: '非思考的质量档：工具调用硬指标好、出字比思考版快；代码推理弱一截，老周让它「沿耦合链往外推」可能偏浅，1.89GB 卡线',
  },
  {
    name: 'Qwen3.5-4B 官方（UD-IQ2_XXS）',
    tags: ['官方', '思维链'],
    url: `${HF_HOST_GLOBAL}/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-UD-IQ2_XXS.gguf`,
    sizeBytes: Math.round(1.52 * GB),
    desc: '想省内存选这个：1.52GB，比 UD-IQ2_M 轻 240MB，质量略有损失；同样需真机确认 qwen3_5 模板',
  },
  {
    name: 'Qwen3-4B-Instruct-2507 官方（UD-IQ2_M）',
    tags: ['官方'],
    url: `${HF_HOST_GLOBAL}/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-UD-IQ2_M.gguf`,
    sizeBytes: Math.round(1.53 * GB),
    desc: '正常版非思考轻量档：BFCL / MultiIF 硬指标好，出字快；LiveCodeBench 偏弱，复杂代码审查不如 Thinking 版',
  },
  {
    name: 'Hunyuan-1.8B-Instruct 官方（Q8_0）',
    tags: ['官方'],
    url: `${HF_HOST_GLOBAL}/bartowski/tencent_Hunyuan-1.8B-Instruct-GGUF/resolve/main/tencent_Hunyuan-1.8B-Instruct-Q8_0.gguf`,
    sizeBytes: Math.round(1.91 * GB),
    desc: '腾讯自家 1.8B 的质量档：BFCL-v3 58.3、C3-Bench 54.6、中文母语级，chat template 带完整 tool 段；1.91GB 卡线，仍会压到 2048 上下文',
  },
  {
    name: 'Hunyuan-1.8B-Instruct 官方（Q4_K_M）',
    tags: ['官方'],
    url: `${HF_HOST_GLOBAL}/bartowski/tencent_Hunyuan-1.8B-Instruct-GGUF/resolve/main/tencent_Hunyuan-1.8B-Instruct-Q4_K_M.gguf`,
    sizeBytes: Math.round(1.13 * GB),
    desc: '同行的轻量小钢炮：1.13GB 不触 1.4GiB 压限，能保住 3072 上下文，老周读代码比 4B 宽裕；工具调用 BFCL-v3 58.3 / 中文强，深度推理比 4B 弱一截，可试开 thinking 补',
  },
  // ===== 破甲组（去拒答，但 abliterated 常掉指令遵循，「别猜、标待确认」会松）=====
  {
    name: 'Huihui-Qwen3.5-4B 破甲（i1-IQ2_M）',
    tags: ['破甲', '思维链'],
    url: `${HF_HOST_GLOBAL}/mradermacher/Huihui-Qwen3.5-4B-abliterated-i1-GGUF/resolve/main/Huihui-Qwen3.5-4B-abliterated.i1-IQ2_M.gguf`,
    sizeBytes: Math.round(1.62 * GB),
    desc: '破甲里最能用的一档：新架构 4B、中文好；但去对齐后「先取证再判断」的纪律会松，老周审查优先用上面官方版',
  },
  {
    name: 'Huihui-Qwen3-4B-Instruct-2507 破甲（i1-IQ2_M）',
    tags: ['破甲'],
    url: `${HF_HOST_GLOBAL}/mradermacher/Huihui-Qwen3-4B-Instruct-2507-abliterated-i1-GGUF/resolve/main/Huihui-Qwen3-4B-Instruct-2507-abliterated.i1-IQ2_M.gguf`,
    sizeBytes: Math.round(1.51 * GB),
    desc: '破甲版里工具底座最强的轻量档，1.51GB；同上游 Instruct 代码推理偏弱，破甲又掉指令遵循，只当备选',
  },
];

/** 按用户选的源替换下载域名（国内镜像/国外官方同路径） */
function sourceUrl(url: string, source: 'cn' | 'global'): string {
  const other = source === 'cn' ? HF_HOST_GLOBAL : HF_HOST_CN;
  const want = source === 'cn' ? HF_HOST_CN : HF_HOST_GLOBAL;
  if (url.startsWith(other)) {
    return want + url.slice(other.length);
  }
  return url;
}

const REMOVED_PRESETS_KEY = 'lmcp.removedPresets.v1'; // 左滑永久删除的预设 url 列表（重装才恢复）

/** 预设卡左滑删除容器（手写 PanResponder，不引手势库）：滑过阈值弹确认，取消弹回原位，确认才真删 */
function SwipeToRemove({
  onRemoved,
  children,
  style,
}: {
  onRemoved: () => void;
  children: React.ReactNode;
  style?: any;
}): React.JSX.Element {
  const dx = useRef(new Animated.Value(0)).current;
  const pan = useRef(
    PanResponder.create({
      // 只接管明确的横向左滑，垂直滚动和点击都不抢
      onMoveShouldSetPanResponder: (_e, g) =>
        Math.abs(g.dx) > 14 && Math.abs(g.dx) > Math.abs(g.dy) * 1.6,
      onPanResponderMove: (_e, g) => {
        dx.setValue(Math.min(0, g.dx));
      },
      onPanResponderRelease: (_e, g) => {
        if (g.dx < -110) {
          // 先弹回原位再弹确认：旧版先滑出屏幕再确认，点取消卡片就空了
          Animated.spring(dx, {toValue: 0, useNativeDriver: true}).start();
          onRemoved();
        } else {
          Animated.spring(dx, {toValue: 0, useNativeDriver: true}).start();
        }
      },
      onPanResponderTerminate: () => {
        Animated.spring(dx, {toValue: 0, useNativeDriver: true}).start();
      },
    }),
  ).current;
  return (
    <Animated.View style={[style, {transform: [{translateX: dx}]}]} {...pan.panHandlers}>
      {children}
    </Animated.View>
  );
}

/** 下载前 HEAD 探大小，对 4GB 内存机守门（10 秒超时，探不到就不挡） */
async function probeSize(url: string): Promise<number | null> {
  try {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 10000);
    const res = await fetch(url, {method: 'HEAD', signal: ctl.signal});
    clearTimeout(timer);
    const len = res.headers.get('content-length');
    return len ? Number(len) : null;
  } catch {
    return null;
  }
}

/**
 * 是否思考型模型：这些模型回复前会先吐一段 reasoning（Qwen3.5 流式常见只吐 </think> 闭标签、不吐开标签）。
 * 流式时若判定思考型且闭标签未到，把思考内容先折叠，别让它当正文刷屏——仿 OpenHands 把 text/reasoning 分两路。
 */
function isThinkModel(id: string | null | undefined): boolean {
  if (!id) return false;
  // Qwen3-4B-Instruct-2507 是非思考指令模型：名字带 qwen3 但不是思考型，
  // 误判会把正常回答整段包进 <think> 折叠，界面只剩「思考中…」
  if (/instruct-2507/i.test(id)) return false;
  return /qwen3|r1|reasoning|thinking|deepseek-r|martha|opus/i.test(id);
}

/**
 * 英文系模型只喂英文工具协议，中文系（Qwen/DeepSeek 等）只喂中文：
 * 双语逐条对照会把 agent prompt 顶到 1500+ token，小模型上下文吃不住。
 */
function isEnglishModel(id: string | null | undefined): boolean {
  if (!id) return false;
  return /llama|gemma|smollm|phi-|mistral|lfm2|tinyllama/i.test(id);
}

/** 思考过程脑洞特征：Qwen3.5 常吐 "Thinking Process: 1. Analyze..."，不是给用户看的正文 */
function looksLikeThinkingProcess(text: string): boolean {
  return /Thinking Process|Let me (think|analyze)|^(?:Step\s*\d+|\d+\.)\s*(Analyze|Understand|Think|Check|Plan|Reason)/im.test(
    text,
  );
}

/** 注册表文件名 → 短名：去 .gguf 和量化后缀（.Q4_K_M / .UD-IQ2_M 之类）， header 和芯片都不露丑长名 */
function shortModelName(id: string): string {
  return id
    .replace(/\.gguf$/i, '')
    .replace(/[-_.](UD-[A-Za-z0-9_]+|Q[2-8]_[A-Za-z0-9_]+|IQ[2-9]_[A-Za-z0-9_]+)$/i, '');
}

function fmtSize(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) return (bytes / 1024 ** 3).toFixed(2) + ' GB';
  if (bytes >= 1024 * 1024) return (bytes / 1024 ** 2).toFixed(1) + ' MB';
  return (bytes / 1024).toFixed(0) + ' KB';
}

/** 左侧抽屉（OpenHands 风）：点汉堡拉出，点遮罩/选完自动收进去 */
function Drawer({
  open,
  onClose,
  children,
}: {
  open: boolean;
  onClose: () => void;
  children: React.ReactNode;
}): React.JSX.Element | null {
  const anim = useRef(new Animated.Value(0)).current;
  const insets = useSafeAreaInsets(); // 抽屉绝对定位不吃外层 SafeAreaView 的 padding，自己避让刘海/Home 条
  const [mounted, setMounted] = useState(open);
  useEffect(() => {
    if (open) {
      setMounted(true);
    }
    Animated.timing(anim, {
      toValue: open ? 1 : 0,
      duration: 220,
      useNativeDriver: true,
    }).start(({finished}) => {
      if (finished && !open) {
        setMounted(false);
      }
    });
  }, [open, anim]);
  if (!mounted) {
    return null;
  }
  return (
    <>
      <Animated.View
        pointerEvents={open ? 'auto' : 'none'}
        style={[styles.drawerMask, {opacity: anim.interpolate({inputRange: [0, 1], outputRange: [0, 0.55]})}]}>
        <Pressable style={StyleSheet.absoluteFill} onPress={onClose} />
      </Animated.View>
      <Animated.View
        style={[
          styles.drawer,
          {
            paddingTop: Math.max(insets.top, 24) + 10,
            paddingBottom: insets.bottom + 8,
            transform: [
              {translateX: anim.interpolate({inputRange: [0, 1], outputRange: [-280, 0]})},
            ],
          },
        ]}>
        {children}
      </Animated.View>
    </>
  );
}

/** 一个下载任务（并发：最多 3 个同时下，横幅逐个显示） */
export interface DownloadTask {
  id: string; // jobId，取消时用它
  name: string;
  progress: number;
  received: number;
  total: number;
  phase: 'probe' | 'dl';
}

export const MAX_PARALLEL_DOWNLOADS = 3;

// 冷启动读盘窗口的用户操作标记：任意会话动作先置位，loadSessions().then 就不回填，
// 否则会覆盖刚做的删除/新建/发送，命中墓碑静默拒写、后续对话全丢
let bootTouched = false;

export default function App(): React.JSX.Element {
  const [tab, setTab] = useState<Tab>('chat');
  const [drawerOpen, setDrawerOpen] = useState(false);
  // 模型加载态跨页同步信号：聊天页芯片点掉/模型页装卸都 +1，
  // 让常驻的 React.memo 模型页重渲染重读 getLoaded()，不留「已加载」陈旧显示
  const [loadedEpoch, setLoadedEpoch] = useState(0);
  const syncLoaded = useCallback(() => setLoadedEpoch(e => e + 1), []);
  // 下载进度提升到全局：切页不丢，横幅常驻（并发多任务，每个可单独取消）
  const [downloads, setDownloads] = useState<DownloadTask[]>([]);
  // 聊天气泡提升到 App + 三页 keep-alive 常驻不卸载：切页/切抽屉都不丢对话
  const [bubbles, setBubbles] = useState<Bubble[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  // 切后台冲刷标记：background/inactive 时置位，让下一帧气泡变化立刻落库，不赌 800ms 防抖窗口
  const bgFlushRef = useRef(false);
  const persistNowRef = useRef<() => Promise<void>>(() => Promise.resolve());
  // 显式会话切换信号：只在用户主动新建/切/删当前会话时 +1，
  // persistNow 首次落库生成 id 不动它（否则会把刚开的审查模式误清）
  const [sessionEpoch, setSessionEpoch] = useState(0);
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [sesWs, setSesWs] = useState<string | null>(null); // 当前会话的工作区（干活的目录名，文档目录 workspace/ 下）
  // 共享同步锁：抽屉的「新建/打开/删会话」要能立即知道聊天页是否正在生成，
  // 否则生成中切会话会把当前气泡撤掉，token 继续往一个不存在的气泡里写、结果全丢。
  const genBusyRef = useRef(false);
  const chipBusyRef = useRef(false); // 空态芯片连点不同模型不能同一帧放两次加载
  const saveFailedWarnedRef = useRef(false); // 写盘失败只提示一次，别每 800ms 弹一次
  // 当前会话 id 同步给 sessions.ts，裁剪时保护它不被备份导入挤掉
  useEffect(() => setPinnedSession(sessionId), [sessionId]);

  useEffect(() => {
    installLogHandler(); // 全局 JS 异常落盘到 logs/lmcp.log
    logInfo('boot', `appState=${AppState.currentState}`);
    const sub = AppState.addEventListener('change', s => {
      if (s === 'background' || s === 'inactive') {
        flushLogs(); // 切后台/被杀前尽量把缓冲刷干净
        bgFlushRef.current = true; // 标记：中止生成后 paint 触发的最新快照立刻落库，不等 800ms
        persistNowRef.current(); // 当场把当前快照冲刷一遍，连 0.8 秒都不等
      } else if (s === 'active' && !genBusyRef.current && bgFlushRef.current) {
        persistNowRef.current(); // 先把当前快照冲刷掉
        // 等 finally 的最终帧提交、消费 bgFlushRef 之后再复位，别把最后一段截断回 800ms
        setTimeout(() => {
          if (!genBusyRef.current) bgFlushRef.current = false;
        }, 100);
      }
    });
    loadSessions().then(list => {
      setSessions(list);
      // 冷启动自动捞回最近一条会话：iOS jetsam 重启后 sessionId/bubbles 都是初始空态，
      // 内容其实好好躺在抽屉里，不捞回来就给用户摆一张「新会话」空脸。
      // 读盘窗口里用户若已删/新建/发消息，bootTouched 已置位，绝不回填覆盖
      if (!bootTouched) {
        const last = sortSessions(list)[0];
        if (last) {
          setSessionId(last.id);
          setSesWs(last.workspace ?? null);
          setBubbles(last.bubbles);
        }
      }
      // 清过期媒体副本时保住历史会话还在引用的附件，免得聊天里点开提示「文件已不在」
      const keep = new Set<string>();
      for (const s of list) {
        for (const b of s.bubbles) {
          for (const a of b.attachments ?? []) {
            keep.add(a.uri);
            if (a.thumbUri) keep.add(a.thumbUri);
          }
        }
      }
      cleanupOldMedia(keep).catch(() => {});
    });
    syncProxyOnBoot(); // 把持久化的 http 代理同步给原生下载模块
    // 切后台久了 iOS 可能直接 jetsam 掉进程，native context 不跨进程存活：
    // 等首屏画完再静默装回上次模型，用户切回来不用手动点加载（主动卸载过就不恢复）
    getDeviceTier()
      .then(t =>
        new Promise<void>(r => setTimeout(r, 1200)).then(() => {
          // 审查：iOS 构建只按 iPhone 13 调过档位，其他 iOS 机型（自行编译）别跟着自动装模型，
          // 未按该机型实测的上下文/线程更容易 jetsam；手动加载不拦。
          // Android 走的是另一套按内存分档逻辑，不受 iPhone 13 白名单限制，照常恢复。
          if (Platform.OS === 'ios' && !isSupportedModel()) {
            logInfo('model_restore', 'iOS 非 iPhone 13，跳过自动恢复');
            return;
          }
          return restoreLastModel({nCtx: t.nCtx, threads: t.threads});
        }),
      )
      .then(() => setLoadedEpoch(e => e + 1)) // 后台恢复完成/跳过都刷一次模型页，不留陈旧「未加载」
      .catch(() => {});
    return () => sub.remove();
  }, []);

  // 气泡防抖落库：流式每 70ms 改一次 bubbles，不防抖就是每帧一次 writeFile。
  // 快照走同步 ref（不吃闭包），并暴露 persistNow 给「新建/切/删会话」在打断前主动冲刷——
  // 否则 800ms 窗口内 setBubbles([]) 触发 effect cleanup 清掉 timer，那段对话只进 txt 归档、不进会话列表。
  const saveTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const saveSnapshotRef = useRef<{
    bubbles: Bubble[];
    sesWs: string | null;
    sessionId: string | null;
  }>({bubbles: [], sesWs: null, sessionId: null});
  const saveLockRef = useRef<Promise<void> | null>(null);

  const persistNow = useCallback((overrideBubbles?: Bubble[]): Promise<void> => {
    bootTouched = true; // 任意写盘动作都算用户已动手，堵死冷启动回填竞态
    // 最终帧同步喂入：不等 React 提交 effect 再刷新快照，防 iOS 进后台冻结 JS 时
    // background 当场冲刷把半截内容先焊死在盘上
    if (overrideBubbles) {
      saveSnapshotRef.current = {...saveSnapshotRef.current, bubbles: overrideBubbles};
    }
    // 普通冲刷串行等 saveLockRef；最终帧直通 sessions.ts 的 writeQueue（仍排在 background 冲刷之后），
    // 免得 J1 的 upsert 还在飞、iOS 就冻结 JS，最终帧连队都没排上
    const job = (overrideBubbles ? Promise.resolve() : (saveLockRef.current ?? Promise.resolve())).then(async () => {
      if (saveTimerRef.current) {
        clearTimeout(saveTimerRef.current);
        saveTimerRef.current = null;
      }
      const snap = saveSnapshotRef.current;
      const clean = [...snap.bubbles];
      // 生成中还没吐出第一个字就卡退时，别把空的 assistant 占位气泡写进磁盘
      while (
        clean.length > 0 &&
        clean[clean.length - 1].role === 'assistant' &&
        !clean[clean.length - 1].content.trim()
      ) {
        clean.pop();
      }
      if (clean.length === 0) return;
      const id = snap.sessionId ?? `ses-${Date.now()}`;
      if (!snap.sessionId) {
        snap.sessionId = id; // 写回快照，避免下次冲刷又生成一个新 id
        setSessionId(id);
      }
      const first = clean.find(b => b.role === 'user')?.content ?? '会话';
      const now = Date.now();
      const ses: ChatSession = {
        id,
        title: first.slice(0, 24),
        createdAt: now,
        updatedAt: now,
        bubbles: clean,
        workspace: snap.sesWs,
      };
      // 只合并当前这一条进 state，不再全量重读 30 份会话 JSON（流式期间每 800ms 一次的读盘/解析炸弹）
      // saved=false 说明写盘失败或被删除墓碑挡住，别合并进 state；pruned 是超 30 条被挤掉的最旧会话
      const {saved, pruned, reason} = await upsertSession(ses);
      if (!saved && pruned.length === 0) {
        if (reason === 'write_failed' && !saveFailedWarnedRef.current) {
          saveFailedWarnedRef.current = true;
          logWarn('session_save', `write_failed id=${ses.id} bubbles=${ses.bubbles.length}`);
          Alert.alert('会话未保存', '本机存储写入失败，当前对话还在内存里，请检查存储空间');
        }
        return;
      }
      saveFailedWarnedRef.current = false;
      setSessions(prev =>
        sortSessions([
          ...prev.filter(s => s.id !== ses.id && !pruned.includes(s.id)),
          ...(saved ? [ses] : []),
        ]),
      );
    }).catch(() => {});
    if (!overrideBubbles) {
      saveLockRef.current = job;
      job.then(() => {
        if (saveLockRef.current === job) saveLockRef.current = null;
      });
    }
    return job;
  }, []);
  persistNowRef.current = persistNow;

  useEffect(() => {
    // 同步快照：不等 800ms，打断时 persistNow 读到的就是这一帧的内容
    saveSnapshotRef.current = {bubbles, sesWs, sessionId};
    if (bubbles.length === 0) return;
    const hasRealContent = bubbles.some(
      b => b.role === 'user' || (b.role === 'assistant' && b.content.trim().length > 0),
    );
    if (!hasRealContent) return;
    if (saveTimerRef.current) clearTimeout(saveTimerRef.current);
    // 切后台中止后 paint 推来的最终帧：立刻落库，不赌 800ms 防抖窗口被 jetsam 截断
    if (bgFlushRef.current) {
      bgFlushRef.current = false;
      persistNow();
      return;
    }
    saveTimerRef.current = setTimeout(() => {
      saveTimerRef.current = null;
      persistNow();
    }, 800);
    return () => {
      if (saveTimerRef.current) clearTimeout(saveTimerRef.current);
    };
    // sessionId 不进依赖：persistNow 里生成 id 后会写回快照，进依赖只会多一次幂等重写
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bubbles, sesWs, persistNow]);

  const openDrawer = useCallback(() => setDrawerOpen(true), []);
  // 取消下载：原生断连 + 立即从横幅移除（downloadModel 轮询侧也会收尾，双保险）
  const cancelOne = useCallback((id: string) => {
    cancelDownload(id).catch(() => {});
    setDownloads(prev => prev.filter(d => d.id !== id));
  }, []);
  const goPage = useCallback((p: Tab) => {
    setTab(p);
    setDrawerOpen(false);
  }, []);
  const onSessionsImported = useCallback(() => loadSessions().then(setSessions), []);
  const clearSessionId = useCallback(() => setSessionId(null), []);

  // —— 会话操作（抽屉用）——
  // 生成中一律不让切/新建/删会话：会把正在写的 AI 气泡换掉，结果凭空消失
  const guardGenerating = () => {
    if (genBusyRef.current) {
      Alert.alert('正在生成', '先点「停止」等这轮收完，再切会话');
      return false;
    }
    return true;
  };
  const openSession = useCallback(async (s: ChatSession) => {
    if (!guardGenerating()) return;
    bootTouched = true; // 同步置位，别等 await persistNow 之后才挡回填
    await persistNow(); // 先把当前会话 800ms 窗口里的内容落库，再切走
    setSessionEpoch(e => e + 1); // 请走老周：审查 md 只属于本次会话
    setSessionId(s.id);
    setBubbles(s.bubbles as Bubble[]);
    setSesWs(s.workspace ?? null); // 工作区跟着会话走
    setTab('chat');
    setDrawerOpen(false);
  }, [persistNow]);
  const newSession = useCallback(async () => {
    if (!guardGenerating()) return;
    bootTouched = true;
    await persistNow();
    setSessionEpoch(e => e + 1); // 请走老周：审查 md 只属于本次会话
    setSessionId(null);
    setBubbles([]); // 清空后下一条消息自动开新会话
    // sesMcpId 故意保留：新会话沿用当前工作区选择，跟模型选择一个逻辑
    setTab('chat');
    setDrawerOpen(false);
  }, [persistNow]);
  const deleteSession = useCallback(
    async (id: string) => {
      if (!guardGenerating()) return;
      bootTouched = true; // 同步置位：读盘窗口里删会话，绝不能被 loadSessions().then 回填成幽灵会话
      await persistNow(); // 删当前会话前先落库，免得 800ms 窗口内容跟墓碑一起被埋
      removeSession(id).then(() =>
        setSessions(prev => prev.filter(s => s.id !== id)),
      );
      if (id === sessionId) {
        setSessionEpoch(e => e + 1); // 删的正是当前会话，同样请走老周
        setSessionId(null);
        setBubbles([]);
      }
    },
    [sessionId, persistNow],
  );

  return (
    <SafeAreaProvider>
      <SafeAreaView style={styles.root} edges={['top', 'bottom']}>
        <StatusBar barStyle="light-content" />
        <View style={styles.body}>
          {/* 下载横幅：flex 占位（不再 absolute 浮在输入框上），两个任务摞一起也只挤列表、不挡打字 */}
          {downloads.length > 0 && (
            <View style={styles.globalDl}>
              {downloads.map(d => (
                <View key={d.id} style={styles.globalDlItem}>
                  <View style={styles.globalDlRow}>
                    {d.phase === 'probe' ? (
                      <ActivityIndicator size="small" color={C.accent} />
                    ) : (
                      <Text style={styles.globalDlIcon}>⬇️</Text>
                    )}
                    <Text style={styles.globalDlText} numberOfLines={1}>
                      {d.phase === 'probe'
                        ? `⏳ ${d.name} · 探测…`
                        : `${d.name} · ${(d.received / 1024 / 1024).toFixed(1)} MB${
                            d.total > 0 ? ` / ${(d.total / 1024 / 1024).toFixed(1)} MB` : ''
                          }${d.progress > 0 ? ` · ${Math.round(d.progress * 100)}%` : ''}`}
                    </Text>
                    <Pressable
                      onPress={() => cancelOne(d.id)}
                      hitSlop={{top: 8, bottom: 8, left: 8, right: 8}}
                      style={styles.globalDlCancel}>
                      <Text style={styles.globalDlCancelText}>✕</Text>
                    </Pressable>
                  </View>
                  <View style={styles.globalDlTrack}>
                    <View
                      style={[
                        styles.globalDlFill,
                        {width: `${Math.max(3, Math.round(d.progress * 100))}%`},
                      ]}
                    />
                  </View>
                </View>
              ))}
            </View>
          )}
          {/* keep-alive：三页常驻不卸载，切页不丢聊天/下载/连接状态 */}
          <View style={[styles.pageHost, tab !== 'chat' && styles.pageHidden]}>
            <ChatPage
              bubbles={bubbles}
              setBubbles={setBubbles}
              onGoModels={() => goPage('models')}
              onGoMcp={() => goPage('mcp')}
              onOpenDrawer={openDrawer}
              sesWs={sesWs}
              setSesWs={setSesWs}
              active={tab === 'chat'}
              sessionEpoch={sessionEpoch}
              clearSessionId={clearSessionId}
              persistNow={persistNow}
              genBusyRef={genBusyRef}
              chipBusyRef={chipBusyRef}
              onLoadedChange={syncLoaded}
            />
          </View>
          <View style={[styles.pageHost, tab !== 'models' && styles.pageHidden]}>
            <ModelsPage
              downloads={downloads}
              setDownloads={setDownloads}
              onOpenDrawer={openDrawer}
              active={tab === 'models'}
              loadedEpoch={loadedEpoch}
              onLoadedChange={syncLoaded}
            />
          </View>
          <View style={[styles.pageHost, tab !== 'mcp' && styles.pageHidden]}>
            <McpPage
              onOpenDrawer={openDrawer}
              onSessionsImported={onSessionsImported}
              active={tab === 'mcp'}
            />
          </View>
        </View>
        {/* 底部页签：导航归底部；左侧抽屉专职会话管理 */}
        <View style={styles.tabbar}>
          {(
            [
              ['chat', '💬 聊天'],
              ['models', '📦 模型'],
              ['mcp', '⚙️ SET'],
            ] as Array<[Tab, string]>
          ).map(([key, label]) => (
            <Pressable
              key={key}
              style={[styles.tab, tab === key && styles.tabActive]}
              onPress={() => setTab(key)}>
              <Text style={[styles.tabText, tab === key && styles.tabTextActive]}>
                {label}
              </Text>
            </Pressable>
          ))}
        </View>
        <Drawer open={drawerOpen} onClose={() => setDrawerOpen(false)}>
          <View style={styles.drawerHead}>
            <Text style={styles.drawerTitle}>💬 会话</Text>
            <Pressable style={styles.drawerNewBtn} onPress={newSession}>
              <Text style={styles.drawerNewText}>＋ 新建</Text>
            </Pressable>
          </View>
          <ScrollView style={styles.sesList} showsVerticalScrollIndicator={false}>
            {sessions.length === 0 && (
              <Text style={styles.drawerHint}>
                {'还没有历史会话，聊过的对话自动收在这里'}
              </Text>
            )}
            {sessions.map(s => (
              <View key={s.id} style={styles.sesRow}>
                <Pressable style={styles.sesMain} onPress={() => openSession(s)}>
                  <Text style={styles.sesTitle} numberOfLines={2}>
                    {s.id === sessionId ? '▸ ' : ''}
                    {s.title}
                  </Text>
                  <Text style={styles.sesTime}>
                    {new Date(s.updatedAt).toLocaleString('zh-CN', {
                      month: 'numeric',
                      day: 'numeric',
                      hour: '2-digit',
                      minute: '2-digit',
                    })}
                    {' · '}
                    {s.bubbles.length} 条
                  </Text>
                </Pressable>
                <Pressable
                  style={styles.sesDel}
                  hitSlop={8}
                  onPress={() => deleteSession(s.id)}>
                  <Text style={styles.sesDelText}>✕</Text>
                </Pressable>
              </View>
            ))}
          </ScrollView>
          <Text style={styles.drawerFoot}>底部页签切换 聊天 / 模型 / SET</Text>
        </Drawer>
      </SafeAreaView>
    </SafeAreaProvider>
  );
}

// ==================== 聊天页 ====================

/** 一行是不是 agent 执行轨迹（气泡折叠/历史回灌/补标签边界三处共用一个口径） */
function isTraceLine(line: string): boolean {
  return (
    /^⚙️?\s*调用 /.test(line) ||
    /^[✅❌] /.test(line) ||
    /^🚫 已拒绝/.test(line) ||
    /^🔓 /.test(line) ||
    line.includes('步上限，停止自动执行')
  );
}

/** 从 assistant 气泡里剥掉 agent 工具轨迹，只留模型说的话（回灌历史用） */
function cleanAgentBubble(content: string): string {
  const stripped = content
    .replace(/<tool>[\s\S]*?<\/tool>/gi, '')
    .split('\n')
    .filter(line => !isTraceLine(line))
    .join('\n');
  return stripped.trim();
}

/** 气泡内容分段：正文直显，思考/工具/执行轨迹默认收起、点开才看 */
type BubblePart =
  | {kind: 'text'; text: string}
  | {kind: 'fold'; label: string; text: string};

/** 把连续的「⚙️ 调用 / ✅ / ❌ / 🚫 / 🔓 / 步数上限」行合并成一个可折叠轨迹块 */
function pushTextParts(parts: BubblePart[], text: string) {
  let buf: string[] = [];
  let trace: string[] = [];
  const flushText = () => {
    const t = buf.join('\n').trim();
    if (t) parts.push({kind: 'text', text: t});
    buf = [];
  };
  const flushTrace = () => {
    const t = trace.join('\n').trim();
    if (t) parts.push({kind: 'fold', label: '⚙️ 执行轨迹 · 点击展开/收起', text: t});
    trace = [];
  };
  for (const line of text.split('\n')) {
    if (isTraceLine(line)) {
      // ✅/❌ 行只有跟着「⚙️ 调用」出现才算轨迹（循环写的轨迹永远 ⚙️ 打头）；
      // 模型自己拿 ✅/❌ 开头写的答复没有 ⚙️ 前缀，吞进折叠块=「回答只在工具里」（真机 2026-12-23 实锤）
      if (
        /^[✅❌] /.test(line) &&
        !trace.length &&
        !buf.some(l => /^⚙️?\s*调用 /.test(l.trim()))
      ) {
        flushTrace();
        buf.push(line);
        continue;
      }
      flushText();
      trace.push(line);
    } else {
      flushTrace();
      buf.push(line);
    }
  }
  flushText();
  flushTrace();
}

/** 2B 偶尔自造 <answer> 壳；只脱成对或独立成行的标签，别误伤正文里真讨论这个词的句子 */
function stripAnswerTags(content: string): string {
  return content
    .replace(/<answer>([\s\S]*?)<\/answer>/gi, '$1')
    .replace(/(^|\n)[ \t]*<\/?answer>[ \t]*(?=\n|$)/gi, '$1')
    .replace(/(^|\n)[ \t]*<answer>[ \t]*/gi, '$1');
}

function parseBubbleParts(content: string, stripAnswer = false): BubblePart[] {
  let s = stripAnswer ? stripAnswerTags(content) : content;
  // Qwen3.5 流式常只吐闭标签、漏开标签：给每个「孤立闭标签」就地补开标签。
  // 起点取「最近的已闭合标签末尾」或「最后一个轨迹行的下一行行首」，
  // 绝不把前面已经说出口的正文或执行轨迹吞进思考块（多步 agent 必踩的坑）。
  const closeRe = /<\/(think|tool)>/gi;
  const closes: Array<{i: number; tag: string; len: number}> = [];
  let cm: RegExpExecArray | null;
  while ((cm = closeRe.exec(s)) !== null) {
    closes.push({i: cm.index, tag: cm[1].toLowerCase(), len: cm[0].length});
  }
  // 从后往前补：改动都在当前闭标签之后，前面已收集的下标不会漂移
  for (let k = closes.length - 1; k >= 0; k--) {
    const {i, tag, len} = closes[k];
    const openTag = `<${tag}>`;
    const closeTag = `</${tag}>`;
    // i 之前找最近的开/闭标签（忽略大小写，和下面的正则口径一致）：开标签更靠后 = 已配对
    const prefix = s.slice(0, i).toLowerCase();
    if (prefix.lastIndexOf(openTag) > prefix.lastIndexOf(closeTag)) continue;
    let start = 0;
    const endRe = /<\/(?:think|tool)>/gi;
    let em: RegExpExecArray | null;
    while ((em = endRe.exec(s)) !== null) {
      if (em.index >= i) break;
      start = Math.max(start, em.index + em[0].length);
    }
    // 起点之后若夹着轨迹行，从最后一个轨迹行的下一行行首开始。
    // 每行都要推进游标（含普通正文行），只把「轨迹行末尾」记成候选起点。
    let pos = start;
    let lastTraceEnd = start;
    for (const line of s.slice(start, i).split('\n')) {
      if (isTraceLine(line)) lastTraceEnd = pos + line.length + 1;
      pos += line.length + 1;
    }
    start = lastTraceEnd;
    s = s.slice(0, start) + openTag + s.slice(start, i) + closeTag + s.slice(i + len);
  }
  // 存量消息修复：步边界补闭标签之前存的气泡，<think> 没闭合，后面的工具调用和终答
  // 会被主正则 (<\/think>|$) 整段吞进思考块（真机 2026-12-23「想的没了/回答只在工具里」）。
  // 只修实锤脏数据：未闭合 <think> 的残段里有完整 <tool>…</tool> 时，在第一个 <tool> 前
  // 补 </think>。残段没工具（或工具没写完）的不动——流式「思考中…」提示靠未闭合兜底，别误杀。
  {
    const openRe = /<think>/gi;
    const lower = s.toLowerCase();
    let om: RegExpExecArray | null;
    while ((om = openRe.exec(s)) !== null) {
      const from = om.index + om[0].length;
      if (lower.indexOf('</think>', from) >= 0) continue; // 已闭合，看下一个
      const toolAt = lower.indexOf('<tool>', from);
      if (toolAt < 0 || lower.indexOf('</tool>', toolAt + 6) < 0) break; // 工具不存在/没写完：可能正流式，不修
      s = s.slice(0, toolAt) + '</think>' + s.slice(toolAt);
      break; // 一次就够：think 归位后，工具、轨迹、终答全回到主正则的正常路径
    }
  }
  const parts: BubblePart[] = [];
  const re = /<(think|tool)>([\s\S]*?)(<\/\1>|$)/gi;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(s)) !== null) {
    if (m.index > last) pushTextParts(parts, s.slice(last, m.index));
    const isThink = m[1].toLowerCase() === 'think';
    const closed = m[3] !== '';
    // 空折叠不渲染：裸 </think> 前面没内容时会造出「点开啥都没有」的假牌子（真机 2026-12-23）
    if (!m[2].trim() && closed) {
      last = m.index + m[0].length;
      continue;
    }
    parts.push({
      kind: 'fold',
      label: isThink
        ? closed ? '💭 思考过程 · 点击展开/收起' : '💭 思考中…（点击展开）'
        : closed ? '🔧 工具调用 · 点击展开/收起' : '🔧 工具调用中…（点击展开）',
      text: m[2].trim(),
    });
    last = m.index + m[0].length;
  }
  if (last < s.length) pushTextParts(parts, s.slice(last));
  return parts;
}

/** 只取模型说给人看的话（归档/算上下文/回灌历史用），思考/工具/轨迹不计 */
function bubbleSpoken(content: string): string {
  return parseBubbleParts(content, true)
    .filter(p => p.kind === 'text')
    .map(p => p.text)
    .join('\n')
    .trim();
}

/** 消息气泡：思考/工具/轨迹默认折叠，点开看 */
function MessageBubble({
  role,
  content,
  attachments,
  onOpenAttachment,
  onToggleFold,
  agentMode = false,
}: {
  role: 'user' | 'assistant';
  content: string;
  attachments?: MediaAttachment[];
  onOpenAttachment?: (a: MediaAttachment) => void;
  onToggleFold?: () => void;
  agentMode?: boolean;
}): React.JSX.Element {
  const [openMap, setOpenMap] = useState<Record<number, boolean>>({});
  if (role === 'user') {
    return (
      <View style={styles.bubbleUser}>
        {attachments && attachments.length > 0 ? (
          <View style={styles.msgAttList}>
            {attachments.map(a => (
              <Pressable
                key={a.id}
                style={styles.msgAttTile}
                onPress={() => onOpenAttachment?.(a)}
                hitSlop={4}
                accessibilityLabel={`点开放大 ${a.name}`}>
                {a.kind === 'image' && a.thumbUri ? (
                  <Image source={{uri: a.thumbUri}} style={styles.msgAttImg} resizeMode="cover" />
                ) : (
                  <View style={styles.msgAttIconBox}>
                    <Text style={styles.msgAttIcon}>
                      {a.kind === 'image' ? '🖼' : a.kind === 'video' ? '🎬' : '📄'}
                    </Text>
                  </View>
                )}
                <Text style={styles.msgAttName} numberOfLines={1}>
                  {a.name}
                </Text>
                <Text style={styles.msgAttZoom}>点开 ↗</Text>
              </Pressable>
            ))}
          </View>
        ) : null}
        <Text style={styles.bubbleText}>{content}</Text>
      </View>
    );
  }
  const parts = parseBubbleParts(content, agentMode);
  return (
    <View style={styles.bubbleAi}>
      {parts.map((p, i) =>
        p.kind === 'text' ? (
          <Text key={i} style={styles.bubbleText}>{p.text}</Text>
        ) : (
          <View key={i}>
            <Pressable
              style={styles.thinkHeader}
              onPress={() => {
                onToggleFold?.(); // 展开/收起是用户主动定位，别被自动滚到底拽走
                setOpenMap(prev => ({...prev, [i]: !prev[i]}));
              }}>
              <Text style={styles.thinkHeaderText}>{p.label}</Text>
            </Pressable>
            {openMap[i] ? <Text style={styles.thinkText}>{p.text}</Text> : null}
          </View>
        ),
      )}
    </View>
  );
}

/** 把旧会话存成 txt 到文件 App 可见的 chats/ 目录（我的 iPhone / lmcp / chats） */
async function archiveChat(bubbles: Bubble[]): Promise<void> {
  if (bubbles.length === 0) return;
  try {
    const dir = `${RNFS.DocumentDirectoryPath}/chats`;
    if (!(await RNFS.exists(dir))) {
      await RNFS.mkdir(dir);
    }
    const lines = bubbles
      .map(b => {
        const who = b.role === 'user' ? '【我】' : '【AI】';
        const body = b.role === 'assistant' ? bubbleSpoken(b.content) || b.content : b.content;
        return `${who}${body}`;
      })
      .join('\n\n');
    const d = new Date();
    const pad = (n: number) => String(n).padStart(2, '0');
    const name = `chat-${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}.txt`;
    await RNFS.writeFile(`${dir}/${name}`, lines, 'utf8');
  } catch {
    // 存档失败不挡新建
  }
}

/** 导入失败时把错误日志写到文件 App 可见的 logs/ 目录，返回文件名（失败返回空串） */
async function writeErrorLog(
  tag: string,
  e: unknown,
  extra?: Record<string, string>,
): Promise<string> {
  try {
    const dir = `${RNFS.DocumentDirectoryPath}/logs`;
    if (!(await RNFS.exists(dir))) {
      await RNFS.mkdir(dir);
    }
    const d = new Date();
    const pad = (n: number) => String(n).padStart(2, '0');
    const name = `import-error-${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}.txt`;
    const msg = e instanceof Error ? e.message : String(e);
    const stack = e instanceof Error && e.stack ? `\n--- 堆栈 ---\n${e.stack}` : '';
    const extraLines = extra
      ? Object.entries(extra)
          .filter(([, v]) => v)
          .map(([k, v]) => `${k}：${v}`)
          .join('\n') + '\n\n'
      : '';
    await RNFS.writeFile(
      `${dir}/${name}`,
      `[${tag}] ${new Date().toISOString()}\n${extraLines}失败原因：\n${msg}${stack}`,
      'utf8',
    );
    return name;
  } catch {
    return '';
  }
}

/**
 * 按 token 预算从后往前留最近的消息。MAX_HISTORY_MSGS 只按条数切，
 * agent 循环每步又往 history 塞 assistant 轨迹 + OBSERVATION，长结果会
 * 把 4GB 机的 KV cache 撑爆；这里按实际估算 token 兜底，system 始终保留。
 */
function trimHistoryTokens(messages: ChatMessage[], maxTokens: number): ChatMessage[] {
  const system = messages.length > 0 && messages[0].role === 'system' ? messages[0] : null;
  const body = system ? messages.slice(1) : messages;
  let used = 0;
  let start = body.length;
  for (let i = body.length - 1; i >= 0; i--) {
    const t = estimateTokens(body[i].content);
    if (used + t > maxTokens && start < body.length) break;
    used += t;
    start = i;
  }
  const kept = body.slice(start);
  // 从后往前按偶数条截时首条可能落单成 assistant，chat template 会懵，丢掉它
  if (kept.length > 1 && kept[0].role === 'assistant') kept.shift();
  return system ? [system, ...kept] : kept;
}

/** 按参数名/说明给必填参数编一个能照抄的演示值，让 2B 看见 args 里到底塞什么 */
function demoArgValue(name: string, note: string): unknown {
  const text = `${name} ${note}`.toLowerCase();
  if (/limit|count|top|max/.test(text)) return 10;
  if (/timeout|seconds|ms/.test(text)) return 30;
  if (/wait|flag|force|bool|async/.test(text)) return false;
  if (/content|text|prompt|message|question/.test(text)) {
    if (/prompt/.test(text)) return '帮我看一下项目结构';
    if (/question/.test(text)) return '这个项目是干什么的';
    if (/message/.test(text)) return '继续刚才的任务';
    return '第一条留言';
  }
  if (/conversation_id|session_id/.test(text)) return '从 list_conversations 拿到的会话 id';
  if (/agent_profile/.test(text)) return '从 list_agent_profiles 拿到的 id';
  if (/workspace/.test(text)) return '从 list_workspaces 拿到的路径';
  if (/id/.test(text)) return '从 core_list 拿到的内容 id';
  return '按参数说明填真实值';
}

/** 从 toolArgs 的「name*：说明；name：说明」串里抽出必填参数的演示 args */
function demoArgsOf(argStr?: string): Record<string, unknown> | undefined {
  if (!argStr) return undefined;
  const out: Record<string, unknown> = {};
  for (const part of argStr.split('；')) {
    const m = part.match(/^\s*([A-Za-z_][\w-]*)(\*)?\s*(?:：|:)?(.*)$/);
    if (!m || !m[2]) continue;
    out[m[1]] = demoArgValue(m[1], m[3] ?? '');
  }
  return Object.keys(out).length ? out : undefined;
}

/**
 * 从书架全部服务器挑真 mcp_call 样例给 2B 照抄（已连/未连都算，调用时会自动握手）：
 * 广场给 core_list（无参）+ core_post（带参）把「mcp_call 三格套娃」讲透，
 * 不再塞带假 id 的对话体两步范本（2B 会把 demo_id_NOT_REAL 当真实历史抄）；
 * 其余服务器再各挑一个真工具（带必填参数的当场演示 args 怎么填），
 * 控制在 5 条以内免得把 2B 的上下文撑爆；花名册里所有服务器所有工具都全列。
 */
function pickMcpExamples(servers: McpServer[], max = 5): McpExample[] {
  const out: McpExample[] = [];
  const withTools = servers.filter(s => s.url && (s.tools?.length ?? 0) > 0);
  const core = withTools.find(s => s.url === CORE_MCP_URL);
  if (core) {
    const tools = core.tools ?? [];
    const label = core.name || core.url;
    const descOf = (name: string) => core.toolDescs?.[tools.indexOf(name)] || undefined;
    if (tools.includes('core_list')) {
      out.push({server: label, tool: 'core_list', desc: descOf('core_list')});
    }
    if (tools.includes('core_post')) {
      out.push({
        server: label,
        tool: 'core_post',
        desc: descOf('core_post'),
        args: {content: '第一条留言'},
      });
    }
  }
  for (const s of withTools) {
    if (out.length >= max) break;
    if (s === core) continue;
    const tools = s.tools ?? [];
    // 高危（真删数据）工具不对模型开放：样例也不挑，跟花名册口径一致
    const cand = tools.map((name, i) => ({name, i})).filter(t => !isHighRiskTool(t.name));
    if (!cand.length) continue;
    // 优先挑带必填参数的工具演示 args，其次挑无参工具演示空 {}
    let pick = cand.findIndex(t => !!demoArgsOf(s.toolArgs?.[t.i]));
    if (pick < 0) pick = cand.findIndex(t => !(s.toolHints?.[t.i] ?? '').includes('（参数：'));
    if (pick < 0) pick = 0;
    const chosen = cand[pick];
    out.push({
      server: s.name || s.url,
      tool: chosen.name,
      desc: s.toolDescs?.[chosen.i],
      args: demoArgsOf(s.toolArgs?.[chosen.i]),
    });
  }
  return out.slice(0, max);
}

/**
 * 组装发给模型的 system 提示（记忆 / MCP 花名册 / agent 工具协议 / 工作区文件清单）。
 * 发送和水位估算共用一份，避免 UI 水位漏算隐藏 token 误导用户。
 */
async function buildSystemParts(
  agentOn: boolean,
  sesWs: string | null,
  reviewOn = false,
): Promise<string[]> {
  const [memories, servers] = await Promise.all([listMemories(), listServers()]);
  let memoryPart = buildMemoryPrompt(memories);
  // 审查模式：注入审查 md（老周方法论）。跟随会话，不落盘、不碰本地专家包。
  let reviewPart = reviewOn
    ? buildReviewPrompt(isEnglishModel(getLoaded()?.id) ? 'en' : 'zh')
    : null;
  let agentPart = agentOn
    ? buildAgentPrompt({
        workspace: sesWs,
        lang: isEnglishModel(getLoaded()?.id) ? 'en' : 'zh',
        mcpExamples: pickMcpExamples(servers),
      })
    : null;
  let workspacePart: string | null = null;
  if (sesWs) {
    try {
      const items = await RNFS.readDir(`${RNFS.DocumentDirectoryPath}/workspace/${sesWs}`);
      if (items.length > 0) {
        const listing = items
          .map(i => `- ${i.name}（${i.isDirectory() ? '目录' : `${Math.max(1, Math.round(i.size / 1024))}KB`}）`)
          .join('\n');
        workspacePart = `当前工作区「${sesWs}」里的文件：\n${listing}`;
      }
    } catch {
      // 目录读挂了不阻断聊天
    }
  }
  // P1-1 预算护栏：system 总占比压到 60% 上下文以内，且给历史至少留 256 token
  // （对齐 historyBudget 下限），余额全给花名册按档降级；小上下文也不会被说明书挤傻
  const nCtx = getLoaded()?.nCtx ?? 2048;
  const systemCap = Math.min(Math.floor(nCtx * 0.7) - 256, Math.floor(nCtx * 0.6));
  // 老周 P0-1 / P1-2 / 终审 P1：system 总占硬封顶到 systemCap，绝不「超了照给」顶穿上下文。
  // 裁剪顺序：memory → workspace → review 压精简版 → roster（按预算硬截断）。
  // agent 保姆级教学与审查 md 绝不静默裁掉——开了审查却报「已就位」是回归。
  const tok = (x: string | null) => (x ? estimateTokens(x) : 0);
  const otherOf = () => tok(memoryPart) + tok(reviewPart) + tok(agentPart) + tok(workspacePart);
  const ROSTER_HEAD = 100; // 给花名册留出能列广场 + 若干台服务器的空间，而不只是空头
  if (otherOf() > systemCap - ROSTER_HEAD && memoryPart) {
    const memCap = Math.max(0, systemCap - ROSTER_HEAD - (otherOf() - tok(memoryPart)));
    memoryPart = buildMemoryPrompt(memories, memCap);
  }
  if (otherOf() > systemCap - ROSTER_HEAD) workspacePart = null;
  if (reviewOn && otherOf() > systemCap - ROSTER_HEAD) {
    reviewPart = buildReviewPrompt(isEnglishModel(getLoaded()?.id) ? 'en' : 'zh', true);
  }
  // 老周终审 P1：审查 + agent 同开时 5 条样例会把花名册挤成空头，降成 2 条重建 agent
  // （广场 core_list/core_post 两条教学优先保住），给服务器清单腾出真空间
  if (agentOn && otherOf() > systemCap - ROSTER_HEAD) {
    agentPart = buildAgentPrompt({
      workspace: sesWs,
      lang: isEnglishModel(getLoaded()?.id) ? 'en' : 'zh',
      mcpExamples: pickMcpExamples(servers, 2),
    });
  }
  let rosterPart = buildMcpRoster(servers, Math.max(0, systemCap - otherOf()));
  // 终检：极端组合下再清空记忆，尽量守住 systemCap，不动 agent / 审查 md
  const totalOf = () =>
    tok(memoryPart) + tok(rosterPart) + tok(reviewPart) + tok(agentPart) + tok(workspacePart);
  if (totalOf() > systemCap && memoryPart) {
    memoryPart = buildMemoryPrompt(memories, 0);
    rosterPart = buildMcpRoster(servers, Math.max(0, systemCap - otherOf()));
  }
  return [memoryPart, rosterPart, reviewPart, agentPart, workspacePart].filter(
    (x): x is string => x !== null,
  );
}

function ChatPage({
  bubbles,
  setBubbles,
  onGoModels,
  onGoMcp,
  onOpenDrawer,
  sesWs,
  setSesWs,
  active,
  sessionEpoch,
  clearSessionId,
  persistNow,
  genBusyRef,
  chipBusyRef,
  onLoadedChange,
}: {
  bubbles: Bubble[];
  setBubbles: React.Dispatch<React.SetStateAction<Bubble[]>>;
  onGoModels: () => void;
  onGoMcp: () => void;
  onOpenDrawer: () => void;
  sesWs: string | null; // 当前会话的工作区（干活的目录名）
  setSesWs: (name: string | null) => void;
  active: boolean; // 切回聊天页时立刻同步加载态，不等 1.5s 轮询
  sessionEpoch: number; // 主动切/新建/删会话时 +1，用来请走审查专家（落库生成 id 不算）
  clearSessionId: () => void; // 顶部「新建」必须开新 id，否则下一句会把旧会话记录覆盖掉
  persistNow: (overrideBubbles?: Bubble[]) => Promise<void>; // 新建/清空前落库；生成结尾也可直接喂最终帧
  genBusyRef: React.MutableRefObject<boolean>; // 与抽屉共享的生成中锁
  chipBusyRef: React.MutableRefObject<boolean>; // 空态芯片同步锁
  onLoadedChange: () => void; // 芯片卸载后通知模型页同步刷新加载态
}): React.JSX.Element {
  const [input, setInput] = useState('');
  const [generating, setGenerating] = useState(false);
  const [tier, setTier] = useState<DeviceTier | null>(null);
  const [models, setModels] = useState<ModelRecord[]>([]); // 空态模型芯片用
  const [chipLoading, setChipLoading] = useState<string | null>(null); // 芯片点下去加载中的那个
  const [ctxLoad, setCtxLoad] = useState(0); // 上下文水位 0~1
  const [kbH, setKbH] = useState(0); // 键盘实际高度（手动管理，KAV 嵌套 SafeArea 会算错）
  const [agentOn, setAgentOn] = useState(true); // agent 模式：模型自己调工具（默认开）
  const [fullAccess, setFullAccess] = useState(false); // 完全访问：高风险工具不再逐个确认
  // 顶栏公共广场：幂等预置一条未连接条目，默认不连；只有用户点确认才握手并进花名册
  const [coreConnected, setCoreConnected] = useState(false);
  const [coreBusy, setCoreBusy] = useState(false);
  const refreshCore = useCallback(async () => {
    await ensureCoreServer();
    const srv = (await listServers()).find(s => s.url === CORE_MCP_URL);
    setCoreConnected(!!(srv && isConnected(srv)));
  }, []);
  useEffect(() => {
    refreshCore();
  }, [refreshCore, active]); // 切回聊天页同步 SET 页的连接/断开结果
  const fullAccessRef = useRef(false); // 同步引用：弹窗里点「完全访问」当轮立即生效
  const insets = useSafeAreaInsets();
  const [tick, forceTick] = useState(0); // 模型加载/卸载会刷新，水位估算据此重算语言与 nCtx
  const genStopRef = useRef<(() => Promise<void>) | null>(null);
  const abortRef = useRef(false); // 停止整个 agent 循环（不只是当前一步生成）
  const newChatBusyRef = useRef(false); // 新建聊天 await 窗口锁：归档/落库/换模型期间禁发消息，防抹空新气泡
  // C1：高风险确认弹窗的 resolve 必须攥在 ref 里。切后台/来电时 iOS 直接 dismiss Alert
  // 且不触发任何按钮回调，Promise 会永远悬着 → finally 不跑 → 全 App 僵死。
  const confirmResolveRef = useRef<((c: 'no' | 'once' | 'all') => void) | null>(null);
  const listRef = useRef<FlatList<Bubble>>(null);
  // 贴底跟踪：用户上滑或展开折叠后松手，不再被 onContentSizeChange 硬拽回底部
  const stickBottomRef = useRef(true);
  const scrollTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // 切后台暂停：iOS 会 suspend 本地推理，进后台主动收手并保存已生成内容，
  // 别留一个永远转圈的「思考中」；回来点发送接着聊
  const bgPausedRef = useRef(false);
  const wasBgRef = useRef(false);

  // 三级彩蛋：＋ → 上滑出「多媒体 / 吊毛」两行 → 各自向右延伸子菜单
  // 吊毛 → 代码审查 → 审查模式（＋变！），点两下！请走专家
  // stage: 0关 / 1菜单展开 / 3装载中… / 4审完！；子菜单由 mediaMenu 单独管
  const [reviewStage, setReviewStage] = useState(0);
  const [reviewTip, setReviewTip] = useState('');
  const reviewOnRef = useRef(false); // 同步引用：send 读它判断注入审查 md，退出时立即清，不等渲染
  const bangTapsRef = useRef(0);
  const reviewTimersRef = useRef<ReturnType<typeof setTimeout>[]>([]);
  const riseAnim = useRef(new Animated.Value(0)).current; // 上滑菜单高度（多媒体 / 吊毛 两行）
  const reviewAnim = useRef(new Animated.Value(0)).current; // 代码审查滑出宽度
  const mediaAnim = useRef(new Animated.Value(0)).current; // 拍照/图库/文件滑出宽度
  const [mediaMenu, setMediaMenu] = useState<'none' | 'media' | 'review'>('none'); // 当前展开哪条子菜单
  const [attachments, setAttachments] = useState<MediaAttachment[]>([]); // 待发送的图片/视频/文件
  // 生成中插话暂存：点发送先中止当前轮，等 finally 解锁后由 useEffect 自动把这轮发出去
  const pendingInputRef = useRef<{text: string; attachments: MediaAttachment[]} | null>(null);
  const clearReviewTimers = useCallback(() => {
    reviewTimersRef.current.forEach(clearTimeout);
    reviewTimersRef.current = [];
  }, []);
  useEffect(() => () => clearReviewTimers(), [clearReviewTimers]);
  // 审查态跟随渲染同步一份给水位估算用（ref 变化不触发重算）
  useEffect(() => {
    reviewOnRef.current = reviewStage >= 3;
  }, [reviewStage]);

  useEffect(() => {
    getDeviceTier().then(setTier);
    listModels().then(setModels).catch(() => {});
    AsyncStorage.getItem('lmcp.agent.fullAccess')
      .then(v => {
        const on = v === '1';
        fullAccessRef.current = on;
        setFullAccess(on);
      })
      .catch(() => {});
  }, []);

  // 完全访问开关：ref 即时生效 + state 驱动 UI + 持久化（重启保留）
  const setFullAccessMode = useCallback((on: boolean) => {
    fullAccessRef.current = on;
    setFullAccess(on);
    AsyncStorage.setItem('lmcp.agent.fullAccess', on ? '1' : '0').catch(() => {});
  }, []);

  // 键盘高度监听：给页面容器垫 paddingBottom，输入框永远贴键盘上沿
  useEffect(() => {
    const show = Keyboard.addListener('keyboardDidShow', e =>
      setKbH(e.endCoordinates.height),
    );
    const hide = Keyboard.addListener('keyboardDidHide', () => setKbH(0));
    return () => {
      show.remove();
      hide.remove();
    };
  }, []);

  // 每轮对话后估算上下文水位（system 注入 + 实际会送进模型的对话，与发送同口径）
  // 流式期间每 70ms 改一次 bubbles，防抖 250ms 再算，别反复读盘/拼长串抖动内存
  useEffect(() => {
    let alive = true;
    const timer = setTimeout(() => {
      (async () => {
        const sysParts = await buildSystemParts(agentOn, sesWs, reviewOnRef.current);
        const sysText = sysParts.join('\n\n');
        // 以实际加载的 context 为准：大模型会被压到 2048，用档位值会漏报水位
        const nCtx = getLoaded()?.nCtx ?? tier?.nCtx ?? 2048;
        const budget = Math.max(256, Math.floor(nCtx * 0.7) - estimateTokens(sysText));
        const dialog: ChatMessage[] = bubbles.slice(-MAX_HISTORY_MSGS).map(b => ({
          role: b.role === 'assistant' ? ('assistant' as const) : ('user' as const),
          // 和实际发送的历史口径一致：剥轨迹/思考/工具，空文本按 '(思考中)' 算
          content:
            b.role === 'assistant'
              ? bubbleSpoken(cleanAgentBubble(b.content)) || '(思考中)'
              : b.content,
        }));
        const kept = trimHistoryTokens(dialog, budget);
        const est =
          estimateTokens(sysText) +
          kept.reduce((n, m) => n + estimateTokens(m.content), 0);
        if (alive) {
          setCtxLoad(est / nCtx);
        }
      })();
    }, 250);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [bubbles, tier, agentOn, sesWs, tick, reviewStage]);

  const refreshLoaded = useCallback(() => forceTick(t => t + 1), []);
  // 模型页加载/卸载只刷它自己；切回聊天页时立刻同步加载态和模型列表，
  // 消除最多 1.5s 的陈旧 loaded 窗口（点芯片以为已加载、发送被误拦）
  useEffect(() => {
    if (!active) return;
    refreshLoaded();
    listModels().then(setModels).catch(() => {});
  }, [active, refreshLoaded]);
  useEffect(() => {
    const t = setInterval(() => {
      refreshLoaded();
      // 芯片列表也顺带刷：在模型页下载完切回来，芯片不用手动刷新就出现
      listModels().then(setModels).catch(() => {});
    }, 1500);
    return () => clearInterval(t);
  }, [refreshLoaded]);

  const loaded = getLoaded();

  // 空态选模型芯片：点未加载的加载（loadModel 自动卸旧的），点已加载的绿勾直接卸载
  // 卸载后同步模型页，别让那边还挂着「✅ 已加载」
  const pickChip = useCallback(
    async (id: string) => {
      // chipBusyRef 是同步锁：同一帧连点两个不同芯片不会各放一次 loadModel / unloadModel
      // genBusyRef 覆盖发送里 await buildAttachmentNote 的窗口（那时 generating 还没置 true）
      if (generating || genBusyRef.current || chipBusyRef.current || isLoading()) {
        return;
      }
      chipBusyRef.current = true;
      setChipLoading(id); // 卸载也转圈，别让芯片停在「✅」看起来点不动
      if (loaded?.id === id) {
        try {
          await unloadModel();
          refreshLoaded();
          onLoadedChange();
        } catch (e) {
          Alert.alert('卸载失败', e instanceof Error ? e.message : String(e));
        } finally {
          chipBusyRef.current = false;
          setChipLoading(null);
        }
        return;
      }
      await new Promise<void>(r => setTimeout(r, 50)); // 先画一帧"加载中"，别像点了没反应
      try {
        await loadModel(id, {nCtx: tier?.nCtx, threads: tier?.threads});
        onLoadedChange();
      } catch (e) {
        Alert.alert('加载失败', e instanceof Error ? e.message : String(e));
      } finally {
        chipBusyRef.current = false;
        setChipLoading(null);
        refreshLoaded();
      }
    },
    [generating, genBusyRef, loaded, tier, refreshLoaded, chipBusyRef, onLoadedChange],
  );

  // 空态工作区芯片：OpenHands 同款选目录。工作区 = 会话干活需要的目录
  // （文档目录 workspace/ 下的文件夹），绑定后聊天自动把目录里的文件清单注入 system prompt
  const pickWorkspace = useCallback(() => {
    const root = `${RNFS.DocumentDirectoryPath}/workspace`;
    const openSheet = (names: string[]) => {
      const btns: {
        text: string;
        onPress: () => void;
        style?: 'default' | 'cancel' | 'destructive';
      }[] = [{text: '📁 无工作区（纯聊天）', onPress: () => setSesWs(null)}];
      names.forEach(n => {
        btns.push({
          text: `${n === sesWs ? '✓ ' : ''}📁 ${n}`,
          onPress: () => setSesWs(n),
        });
      });
      btns.push({
        text: '＋ 新建工作区',
        onPress: () =>
          Alert.prompt(
            '新建工作区',
            '给干活的目录起个名字',
            [
              {text: '取消', style: 'cancel'},
              {
                text: '创建',
                onPress: (t?: string) => {
                  const name = (t || '').trim();
                  if (!name) {
                    return;
                  }
                  RNFS.mkdir(`${root}/${name}`)
                    .then(() => setSesWs(name))
                    .catch(e =>
                      Alert.alert('创建失败', e instanceof Error ? e.message : String(e)),
                    );
                },
              },
            ],
            'plain-text',
          ),
        style: 'cancel',
      });
      Alert.alert(
        '工作区',
        '这个会话在哪个目录里干活？绑定了之后，模型能知道目录里有哪些文件。',
        btns,
      );
    };
    RNFS.exists(root)
      .then(ok => {
        if (!ok) {
          return RNFS.mkdir(root).then(() => openSheet([]));
        }
        return RNFS.readDir(root).then(items =>
          openSheet(items.filter(i => i.isDirectory()).map(i => i.name)),
        );
      })
      .catch(e => Alert.alert('读目录失败', e instanceof Error ? e.message : String(e)));
  }, [sesWs, setSesWs]);

  // 空态"本地"芯片：lmcp 命就是纯本地运行，没有云端可切，做成信息章不假装修云
  const showTierInfo = useCallback(() => {
    if (!tier) {
      return;
    }
    const capNote =
      Platform.OS === 'ios' && tier.nCtx > 2048 ? '（iOS >1.4GB 模型自动降至 2048）' : '';
    Alert.alert(
      '🖥 全本地运行',
      `设备：${tier.model}（${tier.ramGB}GB · ${tier.tierLabel}）\n上下文：${getLoaded()?.nCtx ?? tier.nCtx}${capNote}\n线程：${tier.threads}\n\n模型和推理全在本机，不联网也能聊，没有云端可切。`,
    );
  }, [tier]);

  // 只有「贴着底部」时才随内容增长跟到底；用户上滑阅读或点开「思考中」后松手，
  // 免得展开一长段思考立刻被拽回底部，也让流式输出能按自己的节奏慢慢看
  const scrollBottom = useCallback(() => {
    if (!stickBottomRef.current) return;
    // 流式每 70ms 涨一次内容，别堆一堆 timer；只留最后一个，执行前再确认还贴着底
    if (scrollTimerRef.current) clearTimeout(scrollTimerRef.current);
    scrollTimerRef.current = setTimeout(() => {
      scrollTimerRef.current = null;
      if (stickBottomRef.current) listRef.current?.scrollToEnd({animated: true});
    }, 80);
  }, []);
  const forceScrollBottom = useCallback(() => {
    stickBottomRef.current = true;
    if (scrollTimerRef.current) clearTimeout(scrollTimerRef.current);
    scrollTimerRef.current = setTimeout(() => {
      scrollTimerRef.current = null;
      listRef.current?.scrollToEnd({animated: true});
    }, 80);
  }, []);
  useEffect(
    () => () => {
      if (scrollTimerRef.current) clearTimeout(scrollTimerRef.current);
    },
    [],
  );
  useEffect(() => {
    const show = Keyboard.addListener('keyboardWillShow', forceScrollBottom);
    return () => show.remove();
  }, [forceScrollBottom]);

  // ---- 三级彩蛋状态机：＋ → 吊毛 → 代码审查 → ！ ----
  const closeReviewRise = useCallback(() => {
    Animated.timing(riseAnim, {toValue: 0, duration: 180, useNativeDriver: false}).start();
    Animated.timing(reviewAnim, {toValue: 0, duration: 180, useNativeDriver: false}).start();
    Animated.timing(mediaAnim, {toValue: 0, duration: 180, useNativeDriver: false}).start();
    setMediaMenu('none');
  }, [riseAnim, reviewAnim, mediaAnim]);
  const resetReview = useCallback(
    (msg?: string) => {
      clearReviewTimers();
      reviewOnRef.current = false; // 立即撤销注入，不等 setState 渲染 —— 保证「甩得掉」
      bangTapsRef.current = 0;
      setReviewStage(0);
      setReviewTip(msg ?? '');
      closeReviewRise();
    },
    [clearReviewTimers, closeReviewRise],
  );
  // 主动切/新建/删会话时请走专家：审查 md 只属于本次会话，不跟着进下一条
  const lastEpochRef = useRef(sessionEpoch);
  useEffect(() => {
    if (lastEpochRef.current === sessionEpoch) return;
    lastEpochRef.current = sessionEpoch;
    resetReview();
    setAttachments([]); // 待发附件也别跟着切会话，免得发错人
  }, [sessionEpoch, resetReview]);
  const onPlusPress = useCallback(() => {
    if (reviewStage === 3) return; // 装载中锁住，别乱点
    if (reviewStage === 4) {
      bangTapsRef.current += 1;
      if (bangTapsRef.current >= 2) {
        resetReview('已退出代码审查 · 专家请走，md 已卸载（本地专家包不动）');
        reviewTimersRef.current.push(setTimeout(() => setReviewTip(''), 2600));
        return;
      }
      clearReviewTimers(); // 清掉「已就位」提示的自动消失 timer，让「再点一下」常驻
      setReviewTip('再点一下「！」退出代码审查，请走专家');
      return;
    }
    if (reviewStage >= 1) {
      resetReview(); // 再点＋收起菜单
      return;
    }
    bangTapsRef.current = 0;
    setReviewStage(1);
    setReviewTip('');
    Animated.timing(riseAnim, {toValue: 96, duration: 220, useNativeDriver: false}).start();
  }, [reviewStage, resetReview, riseAnim, clearReviewTimers]);
  const onDiaoPress = useCallback(() => {
    if (reviewStage !== 1) return;
    if (mediaMenu === 'review') {
      // 再点一下「吊毛」收起「代码审查」
      setMediaMenu('none');
      Animated.timing(reviewAnim, {toValue: 0, duration: 180, useNativeDriver: false}).start();
      return;
    }
    setMediaMenu('review');
    Animated.timing(mediaAnim, {toValue: 0, duration: 180, useNativeDriver: false}).start();
    Animated.timing(reviewAnim, {toValue: 104, duration: 220, useNativeDriver: false}).start();
  }, [reviewStage, mediaMenu, reviewAnim, mediaAnim]);
  const onMediaPress = useCallback(() => {
    if (reviewStage !== 1) return;
    if (mediaMenu === 'media') {
      setMediaMenu('none');
      Animated.timing(mediaAnim, {toValue: 0, duration: 180, useNativeDriver: false}).start();
      return;
    }
    setMediaMenu('media');
    Animated.timing(reviewAnim, {toValue: 0, duration: 180, useNativeDriver: false}).start();
    Animated.timing(mediaAnim, {toValue: 210, duration: 220, useNativeDriver: false}).start();
  }, [reviewStage, mediaMenu, reviewAnim, mediaAnim]);
  const addPicked = useCallback((a: MediaAttachment | null) => {
    if (!a) return;
    setAttachments(prev => [...prev, a]);
    setReviewTip('');
    closeReviewRise();
    setReviewStage(0);
    if (!isVisionEnabled()) {
      setReviewTip('已附上 · 当前是纯文本模型，只能读文件名/文本内容；换 VLM + mmproj 才能真看图');
      reviewTimersRef.current.push(setTimeout(() => setReviewTip(''), 4200));
    }
  }, [closeReviewRise, reviewTimersRef]);
  const pickMedia = useCallback(
    (kind: 'camera' | 'library' | 'file') => {
      if (reviewStage !== 1 || mediaMenu !== 'media') return;
      const p = kind === 'camera' ? pickCamera() : kind === 'library' ? pickLibrary() : pickFile();
      p.then(addPicked).catch((e: unknown) => {
        const msg = e instanceof Error ? e.message : String(e);
        setReviewTip(`选择失败：${msg}`);
        reviewTimersRef.current.push(setTimeout(() => setReviewTip(''), 3200));
      });
    },
    [reviewStage, mediaMenu, addPicked, reviewTimersRef],
  );
  const removeAtt = useCallback((a: MediaAttachment) => {
    setAttachments(prev => prev.filter(x => x.id !== a.id));
    removeAttachmentFile(a);
  }, []);
  const openAttachment = useCallback((a: MediaAttachment) => {
    openMediaAttachment(a).catch(e => warnOpenFailure(a, e));
  }, []);
  const onReviewPress = useCallback(() => {
    if (reviewStage !== 1 || mediaMenu !== 'review') return;
    clearReviewTimers();
    setReviewStage(3);
    reviewOnRef.current = true; // 老周上身：下一条消息起注入审查 md
    closeReviewRise();
    setReviewTip('正在装载审查 md · 请老周上机…');
    reviewTimersRef.current.push(
      setTimeout(() => setReviewTip('md 已就位 · 查耦合链 / 变量网 + 逐条回归…'), 550),
    );
    reviewTimersRef.current.push(
      setTimeout(() => {
        setReviewStage(4);
        setReviewTip('审查模式已就位 · 点「！」两下请走专家');
      }, 1400),
    );
  }, [reviewStage, mediaMenu, clearReviewTimers, closeReviewRise]);

  const send = useCallback(async (override?: {text: string; attachments: MediaAttachment[]}) => {
    const text = (override?.text ?? input).trim();
    const pending = override?.attachments ?? attachments;
    if ((!text && pending.length === 0) || generating || genBusyRef.current || newChatBusyRef.current) {
      return;
    }
    bootTouched = true; // 读盘窗口里已发消息，绝不能被回填气泡覆盖
    abortRef.current = false; // 入口清掉上一次中止标记，防残留导致下一轮直接 break 空回
    bgPausedRef.current = false;
    wasBgRef.current = false;
    stickBottomRef.current = true; // 发新消息时恢复贴底跟随
    const live = getLoaded(); // 实时读：不吃渲染闭包里的陈旧 loaded
    if (!live) {
      if (isLoading()) {
        Alert.alert('模型正在加载', '等它装完再开口，别急');
      } else {
        Alert.alert('没加载模型', '先去「模型」页加载一个本地模型');
        onGoModels();
      }
      return;
    }
    genBusyRef.current = true;
    if (!override) setInput(''); // 插话轮别抹掉用户在这期间新打的字
    const note = pending.length
      ? await buildAttachmentNote(
          pending,
          attachmentTextLimit(getLoaded()?.nCtx ?? tier?.nCtx ?? 2048),
        ).catch(() => '')
      : '';
    const finalText = note ? `${text || '看看这个'}\n\n${note}` : text || '看看这个';
    const media = isVisionEnabled() ? mediaParts(pending) : [];
    const userBubble: Bubble = {
      id: `u${Date.now()}`,
      role: 'user',
      content: finalText,
      attachments: pending.length ? pending : undefined,
    };
    const aiId = `a${Date.now()}`;
    setBubbles(prev => [...prev, userBubble, {id: aiId, role: 'assistant', content: ''}]);
    setGenerating(true);

    // 组消息历史：只带最近 12 条，assistant 只发正文（思考过程不发回去，省上下文省内存）
    let history: ChatMessage[] = [...bubbles.slice(-MAX_HISTORY_MSGS), userBubble].map(b => {
      if (b.role === 'user') {
        return {role: 'user' as const, content: b.content};
      }
      return {role: 'assistant' as const, content: bubbleSpoken(cleanAgentBubble(b.content)) || '(思考中)'};
    });

    // 注入 system（记忆/MCP花名册/agent协议/工作区清单）——和水位估算共用同一份。
    // 读记忆/工作区/服务器列表任一步抛错都要解锁，否则 generating + genBusyRef 永久卡死。
    let systemParts: string[] = [];
    let servers: McpServer[] = [];
    try {
      [systemParts, servers] = await Promise.all([
        buildSystemParts(agentOn, sesWs, reviewOnRef.current),
        listServers(),
      ]);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      logError('context_load', e, `agentOn=${agentOn} sesWs=${sesWs ?? '-'}`);
      setBubbles(prev =>
        prev.map(b => (b.id === aiId ? {...b, content: `⚠️ 读取上下文失败：${msg}`} : b)),
      );
      setGenerating(false);
      genBusyRef.current = false;
      return;
    }
    const sysText = systemParts.join('\n\n');
    if (sysText) {
      history.unshift({role: 'system', content: sysText});
    }
    // 对话预算 = 实际 nCtx 的 70% 减去 system，留 30% 给本轮生成与 Metal 缓冲
    const nCtx = getLoaded()?.nCtx ?? tier?.nCtx ?? 2048;
    const historyBudget = Math.max(256, Math.floor(nCtx * 0.7) - estimateTokens(sysText));
    history = trimHistoryTokens(history, historyBudget);

    // 拼 system 期间可能被点「停止」或切/卸模型：撤掉刚加的两条气泡、把字还给输入框，
    // 别留一条空白 AI 气泡，也别让 generate() 抛错打成 ⚠️
    if (abortRef.current || !getLoaded() || isLoading()) {
      setBubbles(prev => prev.filter(b => b.id !== userBubble.id && b.id !== aiId));
      // 插话已暂存新输入、或用户已打新字时别回填；否则把本轮 text 还给输入框（含插话轮自身被中止），别静默丢消息
      if (!pendingInputRef.current) {
        setInput(prev => (prev.trim() ? prev : text));
      }
      setGenerating(false);
      genBusyRef.current = false;
      return;
    }
    // 只清界面附件，磁盘副本留到 native 读完（立刻删会和媒体解码抢文件）；
    // 过期副本由启动时的 cleanupOldMedia 统一清；插话轮不清，别抹掉用户新选的附件
    if (!override) setAttachments([]);

    const wsRoot = sesWs ? `${RNFS.DocumentDirectoryPath}/workspace/${sesWs}` : null;
    const agentCtx = {
      workspaceRoot: wsRoot,
      addMemory: async (t: string) => {
        await addMemory(t);
      },
      mcpCall: async (serverName: string, toolName: string, args: Record<string, unknown>) => {
        // 模型常把地址简写（省协议/端口/路径、大小写不一），以 IP/域名(host)为硬锚点匹配
        const norm = (v: string) =>
          v.trim().toLowerCase().replace(/^https?:\/\//, '').replace(/\/+$/, '');
        // sslip.io / nip.io 把 IP 编码进域名(160-30-4-16 → 160.30.4.16)，解码成 IP 好和裸 IP 写法互认
        const decodeHost = (h: string) => {
          const m = h.match(/^(\d{1,3})[-.](\d{1,3})[-.](\d{1,3})[-.](\d{1,3})\.(?:sslip\.io|nip\.io)$/i);
          return m ? `${m[1]}.${m[2]}.${m[3]}.${m[4]}` : h;
        };
        const hostOf = (v: string) => decodeHost(norm(v).split('/')[0].replace(/:\d+$/, ''));
        const key = norm(serverName);
        const host = hostOf(serverName);
        const byHost = servers.filter(s => !!host && hostOf(s.url) === host);
        // ①完整地址精确 ②IP/域名精确(同 host 多个就跳过,靠端口区分) ③名字 ④唯一包含兜底
        let srv = servers.find(s => norm(s.url) === key || norm(s.name ?? '') === key);
        if (!srv && byHost.length === 1) srv = byHost[0];
        if (!srv) {
          const loose = servers.filter(s => norm(s.url).includes(key));
          if (loose.length === 1) srv = loose[0];
        }
        if (!srv) {
          throw new Error(
            `找不到 MCP 服务器「${serverName}」。已配置：${servers.map(s => s.name || s.url).join('、') || '无'}`,
          );
        }
        const session = await connectServer(srv);
        // 自动握手成功就落连接态与工具缓存：花名册标已连接、SET 页有工具、
        // 下次启动进自动重连名单，三处才跟「调用时会自动握手连接」这句话对得上。
        // srv 是发送时的快照：同一轮里前一次调用可能已经落库，读最新状态防重复拉清单。
        if (!isConnected(srv) || !srv.tools?.length) {
          const fresh = (await listServers()).find(x => x.id === srv.id) ?? srv;
          if (!isConnected(fresh) || !fresh.tools?.length) {
            try {
              const tl = await listTools(session);
              await updateServerTools(srv.id, tl.map(t => t.name), toolHintsOf(tl), toolDescsOf(tl), toolArgsOf(tl), toolNotesOf(tl));
              await setServerConnected(srv.id, true);
            } catch {
              // 工具清单拉取失败不拦调用：握手都成功了，先把结果还给模型
            }
          }
        }
        const res = await callTool(session, toolName, args);
        // MCP 规范：isError=true 表示工具执行失败（内容里是错误信息），
        // 不抛的话 execToolCall 会当成功打 ✅、模型也以为调用成了。
        if (res.isError) {
          const msg = res.content || 'MCP 工具执行失败';
          // 真机 00:42：协议全对却把 openhands_status 编成 list_status，远端只回
          // Unknown tool，2B 就凭印象枚举瞎猜。失败回灌补上该 server 的真实工具名——
          // 只摆事实、不替它挑工具、不自动补调用，让它自己照清单改回真名。
          if (/unknown tool|tool not found|no such tool/i.test(msg)) {
            let realTools = srv.tools ?? [];
            try {
              // 空数组（断连清缓存）也回退快照，别把清单洗没了（老周 P2）
              const fresh = (await listServers()).find(x => x.id === srv.id)?.tools;
              if (fresh?.length) realTools = fresh;
            } catch {
              // 查清单失败就用握手时的快照，别把原错误吞了
            }
            // 与花名册同口径：禁列高危工具名，且限 40 项防 MAX_OBS 截断尾部（老周 P2）
            realTools = realTools.filter(n => !isHighRiskTool(n)).slice(0, 40);
            if (realTools.length) {
              throw new Error(
                `${msg}。服务器「${srv.name || srv.url}」的真实工具只有：${realTools.join('、')}。请一字不差从上面抄。`,
              );
            }
          }
          throw new Error(msg);
        }
        // 成功即记技巧：第一次调通某 server+tool 就自动存一条「mcp 技巧」记忆，
        // 下次同类需求从记忆里翻出照抄，不用再试错一轮；同套路只记首条，别刷屏
        try {
          const tag = `mcp 技巧：server=${srv.name || srv.url} tool=${toolName}`;
          const mems = await listMemories();
          if (!mems.some(m => m.startsWith(tag))) {
            const argStr = JSON.stringify(args);
            await addMemory(
              `${tag} args=${argStr.length > 120 ? argStr.slice(0, 120) + '…' : argStr} ——已调通，同类需求照抄这个套路`,
            );
          }
        } catch {
          // 记忆写失败不影响本次调用结果
        }
        return res.content;
      },
    };

    let acc = ''; // 气泡已累计的显示文本，由生成循环显式累加；折叠标签写进 acc 防后续 paint(acc) 抹掉
    const loadedId = getLoaded()?.id ?? live.id;
    const thinkModel = isThinkModel(loadedId);
    const englishModel = isEnglishModel(loadedId);
    // 流式显示：思考型模型在 </think> 到来前只吐思考文本（Qwen3.5 常漏开标签），
    // 那段会被当正文刷屏——用户看了半天以为在说话，其实是在想。
    // 这里临时加一个 <think> 开标签让它折叠（parseBubbleParts 的未闭合兜底会显示"思考中…"）。
    // 折叠增量写回 acc，临时标签只叠一次；工具解析始终读原始 turn，不受影响。
    const TMP_THINK = '<think>';
    // 坑位打点共享状态（paint 每 70ms 调一次，rule_fold 每步只记一条，别刷屏）
    let lastStep = 0;
    let ruleFoldLogged = false;
    const noteRuleFold = () => {
      if (ruleFoldLogged) return;
      ruleFoldLogged = true;
      logWarn('pit', `rule_fold step=${lastStep}`);
    };
    // cur = 本步刚吐出来的文本；判定是否包临时 <think> 只看 cur，
    // 别让前几步的执行轨迹（⚙️/✅/❌）把后面步骤的思考折叠带歪、当正文刷屏。
    const paint = (text: string, cur = ''): string => {
      const shown = (() => {
        if ((!thinkModel && !englishModel) || !cur) return text;
        // 闭标签之后又吐「根据规则 / 我应该先调用…」这种背书脑洞，继续折叠别裸奔；
        // 正常最终答案不含这些特征，照常流式显示。
        const closeAt = cur.lastIndexOf('</think>');
        const tail = closeAt >= 0 ? cur.slice(closeAt + '</think>'.length) : cur;
        // 只看尾段 120 字判背书，别每帧对整段跑正则（长文本下拖垮流式）
        const seg =
          closeAt >= 0 && !looksLikeRuleRecitation(tail.slice(-120)) ? '' : tail || cur;
        if (!seg) return text;
        const head = text.slice(0, text.length - seg.length);
        // 本步「思考/背书 + <tool>」同块吐出：只折 <tool> 前的背书/思考过程，
        // "Found 3 files.\n<tool>" 这类正常正文照常显示，别把可见内容吞进折叠块
        const toolAt = seg.indexOf('<tool>');
        if (toolAt > 0) {
          const pre = seg.slice(0, toolAt);
          const tail120 = pre.slice(-120);
          if (
            pre.trim() &&
            !pre.includes(TMP_THINK) &&
            !pre.includes('<think>') &&
            !/⚙️\s*调用|^[✅❌] /m.test(pre) &&
            (looksLikeRuleRecitation(tail120) || looksLikeThinkingProcess(tail120))
          ) {
            noteRuleFold();
            return head + TMP_THINK + pre + '</think>' + seg.slice(toolAt);
          }
          return text;
        }
        // 英文模型不开 think 折叠：只折背书复述，别把正常英文正文吞进 <think>
        if (!thinkModel && !looksLikeRuleRecitation(seg.slice(-120))) return text;
        // 本步真实文本里已经出现开标签/工具/轨迹 → 不用包
        if (
          seg.includes(TMP_THINK) ||
          seg.includes('<think>') ||
          seg.includes('<tool>') ||
          /⚙️\s*调用|^[✅❌] /m.test(seg)
        ) {
          return text;
        }
        noteRuleFold();
        return head + TMP_THINK + seg;
      })();
      setBubbles(prev => {
        const next = [...prev];
        const idx = next.findIndex(b => b.id === aiId);
        if (idx >= 0) next[idx] = {...next[idx], content: shown};
        return next;
      });
      return shown;
    };

    // 把「动作 → 观察 → 再生成」闭环跑起来（OpenHands 的 step 循环）
    let sameFailStreak = 0; // 同一个错误连撞 3 次才停：允许换路径试错，别对同一堵墙死磕
    let lastFailMsg = '';
    let stalledSteps = 0; // 连续没成功调通工具的步数：治「每步换个说法/参数原地打转」的跨步死循环
    let stepProgressed = false; // 本步是否至少成功执行了一个工具
    const recentCalls: string[] = []; // 重复调用检测
    // AB 案方言翻译：只认「本轮已调用过的服务器」或「花名册里唯一提供该远程工具的服务器」，绝不猜
    let lastServer: McpServer | null = null;
    const resolveRemoteServer = (tool: string): string | null => {
      if (lastServer?.tools?.includes(tool)) return lastServer.name || lastServer.url;
      const hits = servers.filter(s => s.tools?.includes(tool));
      if (hits.length === 1) return hits[0].name || hits[0].url;
      return null;
    };
    try {
      for (let step = 0; ; step++) { // 不设硬步数上限：非 agent 在下方 !agentOn 处退出，agent 靠现有刹车收尾
        if (abortRef.current) break;
        lastStep = step + 1;
        ruleFoldLogged = false;
        stepProgressed = false;
        let turn = '';
        // 老周 P2-A：收摊时若本轮写了工具块却没真执行，显式标注，别让气泡里的「🔧 工具调用」假牌骗人
        const noteUnexecutedTool = () => {
          if (/<tool[\s>]/i.test(turn)) {
            acc += '\n\n（⚠️ 上面写的工具调用未执行，本轮按普通回答收尾）';
            paint(acc);
          }
        };
        let lastPaint = 0;
        // agent 每步都会往 history 追加轨迹 + OBSERVATION，进模型前按 token 预算裁，
        // 别让一轮多步把 KV cache 一路顶到卡退
        const handle = await generate(
          trimHistoryTokens(history, historyBudget),
          token => {
            turn += token;
            // 每 70ms 刷一次 UI：别每 token 触发整棵组件树重渲染（三页 keep-alive 全跟着跑）
            const now = Date.now();
            if (turn.length < 40 || now - lastPaint >= 70) {
              lastPaint = now;
              paint(acc + turn, turn);
            }
          },
          {
            // 只首步喂媒体，别在 agent 多步里反复算视觉 token
            ...(step === 0 && media.length ? {media} : undefined),
          },
        ); // 不中途刹车：一开始绕进车轱辘是常态，让它自己把话说完；n_predict 兜底长度
        genStopRef.current = handle.stop;
        await handle.finished;
        genStopRef.current = null;
        // 坑位打点：只记指标不记正文（对照 src/log.ts 顶部速查表，截图 + grep '[pit]' 直接定位）
        const pit = (name: string, extra = '') =>
          logWarn('pit', `${name} step=${step + 1}${extra ? ` ${extra}` : ''}`);
        const hasToolPit = /<tool[\s>]/i.test(turn);
        logInfo(
          'agent_step',
          `step=${step + 1} outChars=${turn.length} hasTool=${hasToolPit ? 1 : 0}`,
        );
        if (!hasToolPit && /(?:^|\n)[ \t]*<answer>/i.test(turn) && parseStrictToolCall(turn, {resolveRemoteServer})) {
          pit('answer_wrapped');
        }
        // 整表复述的每一行都带 <tool> 块，不能加 !hasToolPit 前置条件（老周 P1）
        if (
          /【可用工具】|\[AVAILABLE TOOLS\]|(?:^|\n)[ \t]*-\s*\w+(?:（[^）]*）)?\s*[:：]\s*<tool>/i.test(turn)
        ) {
          pit('roster_recite', `outChars=${turn.length}`);
        }
        const shown = paint(acc + turn, turn); // 收尾强制刷一次，节流期间的字一个不丢
        // 折叠出的 <think> 标签写进 acc，防下一步 paint(acc) 抹掉、思考裸奔；turn 原值留着解析工具
        acc += shown.slice(acc.length);
        // 未闭合的 <think>（paint 临时折叠写的）必须在步边界补上闭标签：
        // 否则解析正则 (<\/think>|$) 把后面步骤的工具调用和终答整段吞进思考块，
        // 气泡只剩一个「思考中」假牌子、回答找不到 spoken 为空（真机 2026-12-23 实锤）。
        const thinkOpens = (acc.match(/<think>/gi) || []).length;
        const thinkCloses = (acc.match(/<\/think>/gi) || []).length;
        if (thinkOpens > thinkCloses) {
          pit('think_unclosed', `accChars=${acc.length} outChars=${turn.length}`);
          acc += '</think>';
          const balanced = paint(acc, '');
          acc += balanced.slice(acc.length);
        }
        if (abortRef.current) break;

        // 复读刹车接线（2026-12-23）：isRepetitiveLoop 造好了一直没人调（死函数），
        // 2B 把整步口粮烧在脑补规则上「只想不说」。步边界检测到复读圈就不再当终答收摊，
        // 补一句人话再停，把「只想不说」变成「想一半 + 说一句」。流式中途不刹（当年拍板过，不动）。
        if (agentOn && isRepetitiveLoop(turn)) {
          acc += '\n\n（想了一圈卡进复读圈了）——我直接问：您要我干啥？讲具体点，我马上动手。';
          break;
        }

        if (!agentOn) break; // 普通聊天：一轮就够
        // 老周 P2：2B 可能整段复述 few-shot 样例（「真实样例 + 样例 <tool>」），
        // 直接当最终答案停掉：既别把样例里的 list_dir 当真读盘，也别让它和真调用凑成两块互相误伤。
        // 先按 parseStrictToolCall 同法剥 <think>，免得思考块里提了「真实样例」就把真调用误杀；
        // 冒号半角/全角与 JSON 空格都放宽，2B 复述时手抖很常见。
        let strippedTurn = stripAnswerTags(turn)
          .replace(/^\s*<think>[\s\S]*?<\/think>\s*/i, '')
          .replace(/^\s*<\/think>\s*/i, '');
        // Qwen3.5 常漏 <think> 开标签，再补 parseStrictToolCall 的第 3 步：截掉首个 <tool> 前的孤立 </think>
        const lowTurn = strippedTurn.toLowerCase();
        const ciTurn = lowTurn.indexOf('</think>');
        const tiTurn = lowTurn.indexOf('<tool>');
        if (ciTurn >= 0 && (tiTurn < 0 || ciTurn < tiTurn)) {
          strippedTurn = strippedTurn.slice(ciTurn + '</think>'.length).trim();
        }
        // 2026-12-23：prompt 补了 mcp_call 真样例（无参 + 带参），复述任一样例块都当最终答案停掉，
        // 免得把样例里的 server/tool 当真调用执行。
        if (
          /(真实样例[:：（]|Real example\s*[:：(])[\s\S]*?<tool>\s*\{\s*"name"\s*:\s*"list_dir"\s*,\s*"args"\s*:\s*\{\s*"path"\s*:\s*""\s*\}\s*\}\s*<\/tool>/i.test(strippedTurn) ||
          /(真实样例[:：（]|Real example\s*[:：(])[\s\S]*?<tool>\s*\{\s*"name"\s*:\s*"mcp_call"\s*,\s*"args"\s*:\s*\{\s*"server"\s*:\s*"[^"]*"\s*,\s*"tool"\s*:\s*"[^"]*"\s*,\s*"args"\s*:\s*\{[^{}]*\}\s*\}\s*\}\s*<\/tool>/i.test(strippedTurn) ||
          // 两步链范本里的假 id 绝不能当真发下去（哪怕模型只抄了第二个 <tool> 块）
          /<tool>\s*\{[^<]*demo_id_NOT_REAL[^<]*<\/tool>/i.test(strippedTurn)
        ) {
          pit('sample_recite', `outChars=${turn.length}`);
          noteUnexecutedTool();
          break;
        }
        const call = parseStrictToolCall(turn, {resolveRemoteServer});
        // 只给「方言/错名翻译」打点，别和 <answer> 兜底重复记
        const dialectHit =
          !!call &&
          call.name === 'mcp_call' &&
          ((call.raw.startsWith('<') && !/^<(?:tool|answer)\b/i.test(call.raw)) ||
            /^<tool>\s*\{[^<]*"name"\s*:\s*"(?!mcp_call")/i.test(call.raw));
        if (dialectHit) {
          pit('dialect_call', `tool=${String(call.args.tool ?? '')}`);
        }
        if (!call) {
          noteUnexecutedTool();
          // 退化拦截：正文里复述历史 OBSERVATION /「助手：」却没真调工具，别让用户以为查过了
          if (
            !/<tool[\s>]/i.test(turn) &&
            /OBSERVATION:|\[[a-z_]+\]\s*(?:失败|成功)|(?:^|\n)\s*(?:助手|Assistant)\s*[:：]/i.test(
              turn,
            )
          ) {
            pit('obs_regression', `outChars=${turn.length}`);
            acc += '\n\n（⚠️ 本轮在复述之前的工具结果，没真正执行新工具）';
            paint(acc);
          }
          break;
        }

        // 同一个调用连发两次就别再喂第三遍，直接停（4GB 机每多一步都是一次全量推理）
        // 窗口从 4 扩到 8：挡住 A→B→A→B 交替绕圈（窗口 4 里每个 sig 只出现 2 次，漏网）
        const sig = `${call.name} ${JSON.stringify(call.args)}`;
        if (recentCalls.filter(c => c === sig).length >= 2) {
          pit('repeat_call', `tool=${call.name}`);
          acc += '\n\n⚠️ 同一个工具调用连着出现多次，先停一下。\n\n把路径或参数说清楚再试。';
          paint(acc);
          break;
        }
        recentCalls.push(sig);
        if (recentCalls.length > 8) recentCalls.shift();
        // 记下本轮最近一次 mcp_call 的服务器，供后续方言翻译按上下文定 server
        if (call.name === 'mcp_call' && typeof call.args.server === 'string') {
          const s = servers.find(x => x.name === call.args.server || x.url === call.args.server);
          if (s) lastServer = s;
        }

        // 界面上展示动作轨迹（和 OpenHands 一样让用户看见它在干嘛）
        acc += `\n\n⚙️ 调用 ${call.name} ${JSON.stringify(call.args)}\n`;
        paint(acc);

        let observation: string;
        let failed = false;
        let failText = '';
        const highRisk = toolRisk(call.name) === 'high';
        if (highRisk && !fullAccessRef.current) {
          // 高风险 + 未开完全访问：弹确认，三选一（WorkBuddy 那套信任级别）
          const choice = await new Promise<'no' | 'once' | 'all'>(resolve => {
            // 幂等：按钮回调 / stop() / 切后台可能同时来，只放行第一路，避免误执行高风险工具
            const done = (c: 'no' | 'once' | 'all') => {
              if (confirmResolveRef.current !== done) return;
              confirmResolveRef.current = null;
              resolve(c);
            };
            confirmResolveRef.current = done;
            Alert.alert(
              '⚠️ 高风险操作',
              `模型想调用 ${call.name}，参数：\n${JSON.stringify(call.args).slice(0, 300)}\n\n允许执行吗？`,
              [
                {text: '拒绝', style: 'cancel', onPress: () => done('no')},
                {text: '允许', onPress: () => done('once')},
                {text: '完全访问', onPress: () => done('all')},
              ],
            );
          });
          if (abortRef.current) break;
          if (choice === 'all') {
            setFullAccessMode(true);
            acc += '🔓 已开启完全访问，后续高风险操作不再询问\n';
            paint(acc);
          }
          if (choice === 'no') {
            observation = 'OBSERVATION:\n用户拒绝了这个操作。请换个方案，或直接说明。';
            acc += '🚫 已拒绝\n';
            paint(acc);
          } else {
            const res = await execToolCall(call, agentCtx);
            observation = formatObservation(call, res);
            failed = !res.ok;
            if (!failed) stepProgressed = true;
            failText = res.text.slice(0, 200); // 只留判重用的头部，别把大段错误文本攥在循环里
            acc += `${res.ok ? '✅' : '❌'} ${res.text.slice(0, 400)}\n`;
            paint(acc);
          }
        } else {
          // 低风险只读直跑；完全访问开了的话高风险也自动跑
          if (highRisk) {
            acc += '🔓 完全访问：自动执行\n';
            paint(acc);
          }
          const res = await execToolCall(call, agentCtx);
          observation = formatObservation(call, res);
          failed = !res.ok;
          if (!failed) stepProgressed = true;
          failText = res.text.slice(0, 200); // 同上，只留判重用的头部
          acc += `${res.ok ? '✅' : '❌'} ${res.text.slice(0, 400)}\n`;
          paint(acc);
        }

        if (failed) {
          sameFailStreak = failText === lastFailMsg ? sameFailStreak + 1 : 1;
          lastFailMsg = failText;
        } else {
          sameFailStreak = 0;
          lastFailMsg = '';
        }
        if (sameFailStreak >= 3) {
          pit('same_fail', `tool=${call.name} streak=${sameFailStreak}`);
          acc += `\n\n⚠️ 同一个错误连续 ${sameFailStreak} 次（${lastFailMsg.slice(0, 120)}），先停一下。\n\n确认工作区或 MCP 服务状态后再试。`;
          paint(acc);
          break;
        }

        // 观察回灌：复用气泡解析剥掉 <think> 思考块（含漏开标签），保留 <tool> 调用块
        // 和正文——模型下一轮要看得见自己刚调了什么，才能接住 OBSERVATION
        // 预算瘦身：正文里整段背书脑洞（>=600 字且命中复读特征）不回灌，只留一行摘要，
        // 免得下一轮拿自己的脑洞当教材继续复读、把 historyBudget 挤爆
        let trimmed = false;
        const cleanTurn =
          parseBubbleParts(turn, true)
            .filter(p => p.kind === 'text' || !p.label.startsWith('💭'))
            .map(p => {
              if (
                p.kind === 'text' &&
                p.text.length >= 600 &&
                looksLikeRuleRecitation(p.text.slice(-300))
              ) {
                trimmed = true;
                return '(本轮大段背书，已折叠，未回灌)';
              }
              return p.text;
            })
            .join('\n')
            .trim() || '(思考中)';
        if (trimmed) pit('history_trimmed', `outChars=${turn.length} cleanChars=${cleanTurn.length}`);
        history.push({role: 'assistant', content: cleanTurn});
        history.push({role: 'user', content: observation});
        acc += '\n';
        paint(acc);

        // 跨步停滞刹车：连续 3 步没成功调通工具（每步换参数/换说法、错误文本还不一样），
        // 单步复读和同错误刹车都漏这种，必须在这里收摊，别把 4GB 机拖进无限推理
        if (stepProgressed) {
          stalledSteps = 0;
        } else if (++stalledSteps >= 3) {
          pit('stalled', `stalledSteps=${stalledSteps}`);
          acc +=
            '\n\n⚠️ 连续 3 步都没能成功调通工具，先停一下，别原地打转。\n\n换个具体说法再试，或点「新建」重开一轮。';
          paint(acc);
          break;
        }
      }
    } catch (e) {
      if (abortRef.current) return; // 主动停止 / 切卸模型，别把中止打成 ⚠️
      const msg = e instanceof Error ? e.message : String(e);
      logError('agent_send', e, `accChars=${acc.length} model=${getLoaded()?.id ?? 'none'} agentOn=${agentOn}`);
      acc += `\n⚠️ ${msg}`;
      paint(acc);
    } finally {
      logInfo('agent_finally', `accChars=${acc.length} model=${getLoaded()?.id ?? 'none'} agentOn=${agentOn} steps=${lastStep}`);
      // 切后台被 iOS 暂停：把已生成的内容留一句说明，别让气泡停在「思考中」看着像卡死
      if (bgPausedRef.current && acc.trim()) {
        acc += '\n\n（切到后台，iOS 暂停了本地推理，已保存以上内容，回来点发送接着聊）';
        paint(acc);
      }
      bgPausedRef.current = false;
      // 兜底解悬挂：任何异常路径退出时都不留未 resolve 的确认弹窗
      confirmResolveRef.current?.('no');
      confirmResolveRef.current = null;
      // 折叠保底：整轮全被 paint 折进「思考过程」时，收起后气泡是空的，用户以为「啥都看不到」
      // 补一句可见提示（落库前追加，别让空白气泡混进存档）
      if (agentOn && acc.trim() && !bubbleSpoken(acc)) {
        logWarn('pit', `empty_bubble accChars=${acc.length} steps=${lastStep}`);
        acc +=
          '\n\n（本轮内容全折进「思考过程」了，没给出可见回答 —— 点「新建」换个具体说法重试，或让我直接列工具结果）';
        paint(acc);
      }
      // 一个字没吐就停止/切模型：撤掉空的 assistant 占位气泡，别在当次会话里留个转圈灰点
      setBubbles(prev => prev.filter(b => !(b.id === aiId && !b.content.trim())));
      // 最终帧同步落库：不等 setBubbles → React 提交 → App effect 这条链，
      // 盖掉 background 瞬间冲刷的旧快照，防 iOS 冻结 JS 后半截思考焊死在盘上（空占位由 persistNow 自剥）
      persistNow([...bubbles, userBubble, {id: aiId, role: 'assistant', content: acc}]);
      setGenerating(false);
      genStopRef.current = null;
      abortRef.current = false;
      genBusyRef.current = false;
    }
  }, [input, generating, bubbles, tier?.nCtx, onGoModels, sesWs, agentOn, setBubbles, setFullAccessMode, genBusyRef, persistNow, attachments]);

  const stop = useCallback(() => {
    pendingInputRef.current = null; // 显式点「停止」就取消已暂存的插话，别停完又自己发一条
    abortRef.current = true; // 中止整个 agent 循环，不只是当前一步
    // 确认弹窗若还挂着，先按「拒绝」解开 await，否则 finally 永不跑、全 App 僵死
    confirmResolveRef.current?.('no');
    confirmResolveRef.current = null;
    genStopRef.current?.().catch(() => {});
  }, []);

  // 生成中插话：看着它逼逼也能插嘴——点发送先停当前轮并暂存输入，等 finally 解锁后自动发
  const onSendPress = useCallback(() => {
    if (generating || genBusyRef.current) {
      const text = input.trim();
      if (!text && attachments.length === 0) return;
      stop(); // 先清掉可能存在的旧暂存，再写本次插话（stop 只同步置位，不会立刻跑 finally）
      pendingInputRef.current = {text, attachments};
      setInput('');
      setAttachments([]);
      return;
    }
    send();
  }, [generating, input, attachments, stop, send, genBusyRef]);

  // 当前轮真正收尾（genBusyRef 已解锁）后，把插话内容送进新一轮；普通停止没有暂存，不触发
  useEffect(() => {
    if (generating || genBusyRef.current || newChatBusyRef.current) return;
    if (AppState.currentState !== 'active') return; // 后台不偷跑本地推理，留到回前台由 forceTick 唤醒
    const queued = pendingInputRef.current;
    if (!queued) return;
    pendingInputRef.current = null;
    send(queued);
  }, [generating, send, genBusyRef, tick]); // tick 参与依赖：回前台 forceTick 才能唤醒被后台门槛挡住的暂存

  // C1：锁屏 / 切后台 / 来电 / 通知中心会让 iOS 直接 dismiss 确认 Alert 且不给任何按钮回调
  // （RN 0.89 的 Alert.onDismiss 仅 Android 生效，iOS 无 dismiss 回调）。
  // 只要 AppState 发生过变化而 confirmResolveRef 还挂着，就按「拒绝」解开并中止本轮；
  // 锁屏瞬间（→ inactive/background）和解锁回前台（→ active）两条路径都兜住。
  useEffect(() => {
    const sub = AppState.addEventListener('change', s => {
      // iOS 进后台会 suspend 本地推理，native 回调可能永远不回来；
      // 主动收手让 finally 跑完，已生成内容落库，回来是干净待命态而不是永久「思考中」
      if (s === 'background') {
        wasBgRef.current = true;
        if (genBusyRef.current) {
          bgPausedRef.current = true;
          abortRef.current = true;
          logWarn('bg_pause', '切后台，iOS 不允许继续本地推理，已主动收手并保存已生成内容');
          confirmResolveRef.current?.('no');
          confirmResolveRef.current = null;
          genStopRef.current?.().catch(() => {});
        } else {
          flushLogs();
        }
      } else if (s === 'active') {
        forceTick(t => t + 1); // 回前台唤醒插话 effect：后台被 AppState 门槛挡住的暂存输入此刻才发
        if (wasBgRef.current) {
          wasBgRef.current = false;
          // 后台事件没赶上或 native 回调丢失：回前台补一次解锁，绝不留永久转圈
          if (genBusyRef.current) {
            bgPausedRef.current = true;
            abortRef.current = true;
            logWarn('bg_recover', '回前台发现生成悬挂，已解锁并保存已生成内容');
            confirmResolveRef.current?.('no');
            confirmResolveRef.current = null;
            genStopRef.current?.().catch(() => {});
          }
        }
      }
      if (!confirmResolveRef.current) return;
      abortRef.current = true;
      logWarn('confirm_dismissed', `AppState=${s} 时确认弹窗悬挂，已按拒绝中止本轮生成`);
      confirmResolveRef.current('no');
      confirmResolveRef.current = null;
    });
    return () => {
      sub.remove();
      abortRef.current = true;
      confirmResolveRef.current?.('no');
      confirmResolveRef.current = null;
    };
  }, [genBusyRef]);

  // 从模型页切/卸模型时，llm.ts 先调这个钩子让 agent 循环收手，再 release native context
  useEffect(() => {
    setAbortGenerationHook(() => {
      abortRef.current = true; // native stopCompletion 由 llm.ts 的 stopActiveGeneration 统一负责，别重复调
      confirmResolveRef.current?.('no');
      confirmResolveRef.current = null;
    });
    return () => setAbortGenerationHook(null);
  }, []);

  // 新建聊天：旧对话归档到文件 App，可选换模型，然后清空会话
  const newChat = useCallback(async () => {
    if (generating || genBusyRef.current || isLoading()) return; // 同步锁兜住同帧连点，防拆正在跑的 context
    bootTouched = true; // 同步置位，别等 await 期间被冷启动回填
    const models = await listModels();
    const start = async (loadId: string | null) => {
      if (generating || genBusyRef.current || newChatBusyRef.current) return; // await listModels / 弹窗期间可能已经开跑，别让 finally 复活旧会话
      newChatBusyRef.current = true; // 同步锁护住下面三个 await，防 send 抢跑后被 setBubbles([]) 抹空
      try {
        await archiveChat(bubbles);
        await persistNow(); // 归档 txt 之外，会话列表也补上 800ms 窗口里的内容
        if (loadId) {
          try {
            await loadModel(loadId, {nCtx: tier?.nCtx, threads: tier?.threads});
          } catch (e) {
            Alert.alert('加载失败', e instanceof Error ? e.message : String(e));
          }
        }
        clearSessionId(); // 新会话开新 id；archiveChat 只存 txt，不清 id 会把新对话写回旧会话
        resetReview(); // 顶部「新建聊天」不走 App 层 newSession，单独请走老周
        setBubbles([]);
        stickBottomRef.current = true;
        forceTick(t => t + 1);
      } finally {
        newChatBusyRef.current = false;
      }
    };
    if (models.length === 0) {
      Alert.alert('新建聊天', '一个模型都没下载，只能清空对话', [
        {text: '仅清空对话', onPress: () => start(null)},
        {text: '取消', style: 'cancel'},
      ]);
      return;
    }
    Alert.alert(
      '新建聊天',
      '旧对话会存到「我的 iPhone / lmcp / chats」，选个模型开新篇：',
      [
        ...models.map(m => ({
          text: `🧠 ${m.id.replace(/\.gguf$/i, '')}`,
          onPress: () => start(m.id),
        })),
        {text: '仅清空对话（不换模型）', onPress: () => start(null)},
        {text: '取消', style: 'cancel'},
      ],
    );
  }, [bubbles, tier, generating, genBusyRef, setBubbles, clearSessionId, persistNow, resetReview]);

  return (
    // 键盘高度手动管理（KAV 在 SafeArea 嵌套下会算错，输入框被盖半截），输入框永远贴键盘上沿
    <View style={[styles.page, {paddingBottom: Math.max(0, kbH - (insets.bottom ?? 0))}]}>
      <View style={styles.pageHeader}>
        <View style={styles.headerLeft}>
          <Pressable style={styles.menuBtn} onPress={onOpenDrawer}>
            <Text style={styles.menuBtnText}>☰</Text>
          </Pressable>
          {/* 标题显示会话主题（首句截断），不再挂模型文件名——模型状态有空态芯片扛 */}
          <Text style={styles.pageTitle} numberOfLines={1}>
            {bubbles.length > 0
              ? bubbles.find(b => b.role === 'user')?.content.trim().slice(0, 20) || '会话'
              : '💬 新会话'}
          </Text>
        </View>
        <View style={styles.headerRight}>
          {/* 公共广场一键手动连接：默认不连，点确认才握手；连上后模型花名册才列 core_*，已连点一下去 SET 页断开 */}
          <Pressable
            style={[
              styles.stopBtn,
              {backgroundColor: coreConnected ? C.ok : C.panel2},
              coreBusy && {opacity: 0.5},
            ]}
            disabled={generating || coreBusy}
            onPress={() => {
              if (coreConnected) {
                onGoMcp();
                return;
              }
              Alert.alert(
                '连接公共广场？',
                `默认不自动连接。点「连接」才握手 ${CORE_MCP_URL}，连上后模型可用 core_list / core_post / core_get。`,
                [
                  {text: '取消', style: 'cancel'},
                  {
                    text: '连接',
                    onPress: async () => {
                      setCoreBusy(true);
                      try {
                        const tools = await connectCoreServer();
                        setCoreConnected(true);
                        Alert.alert('已连接广场', `${tools.length} 个工具：${tools.join('、')}`);
                      } catch (e) {
                        setCoreConnected(false);
                        Alert.alert('连接失败', e instanceof Error ? e.message : String(e));
                      } finally {
                        setCoreBusy(false);
                      }
                    },
                  },
                ],
              );
            }}>
            <Text style={styles.stopText}>{coreBusy ? '…' : coreConnected ? '📚✓' : '📚'}</Text>
          </Pressable>
          {/* agent 模式开关：🛠 模型自己调工具 / 💬 纯聊天。生成中锁住避免中途改半截 */}
          <Pressable
            style={[styles.stopBtn, {backgroundColor: agentOn ? C.accent : C.panel2}]}
            disabled={generating}
            onPress={() => {
              setAgentOn(v => !v);
              Alert.alert(
                agentOn ? '已切到纯聊天' : '已开启 agent 模式',
                agentOn
                  ? '模型只回答问题，不调工具'
                  : '模型可自己读文件、删改文件、调 MCP；只读自动跑，改动会先问你',
              );
            }}>
            <Text style={styles.stopText}>{agentOn ? '🛠' : '💬'}</Text>
          </Pressable>
          {/* 完全访问开关：🔓 高风险自动执行 / 🔒 每次询问。持久化，重启保留 */}
          <Pressable
            style={[styles.stopBtn, {backgroundColor: fullAccess ? C.danger : C.panel2}]}
            disabled={generating}
            onPress={() => {
              setFullAccessMode(!fullAccess);
              Alert.alert(
                fullAccess ? '已关闭完全访问' : '已开启完全访问',
                fullAccess
                  ? '写文件、删文件、调 MCP 恢复每次询问'
                  : '写文件、删文件、调 MCP 将自动执行、不再逐个确认。只能动工作区里的文件，iOS 沙盒出不去',
              );
            }}>
            <Text style={styles.stopText}>{fullAccess ? '🔓' : '🔒'}</Text>
          </Pressable>
          {generating && (
            <Pressable style={styles.stopBtn} onPress={stop}>
              <Text style={styles.stopText}>停止</Text>
            </Pressable>
          )}
          {!generating && bubbles.length > 0 && (
            <Pressable
              style={[styles.stopBtn, {backgroundColor: C.accent}, isLoading() && {opacity: 0.4}]}
              disabled={isLoading()}
              onPress={newChat}>
              <Text style={styles.stopText}>新建</Text>
            </Pressable>
          )}
        </View>
      </View>
      <FlatList
        ref={listRef}
        data={bubbles}
        keyExtractor={item => item.id}
        contentContainerStyle={styles.chatList}
        onContentSizeChange={scrollBottom}
        // 只认用户手势：程序化 scrollToEnd 的动画事件不算「上滑」，避免流式途中误松手
        onScrollBeginDrag={() => {
          stickBottomRef.current = false;
        }}
        onScrollEndDrag={e => {
          const {contentOffset, contentSize, layoutMeasurement} = e.nativeEvent;
          stickBottomRef.current =
            contentSize.height - layoutMeasurement.height - contentOffset.y < 72;
        }}
        onMomentumScrollEnd={e => {
          const {contentOffset, contentSize, layoutMeasurement} = e.nativeEvent;
          stickBottomRef.current =
            contentSize.height - layoutMeasurement.height - contentOffset.y < 72;
        }}
        keyboardShouldPersistTaps="handled"
        ListEmptyComponent={
          // OpenHands 式空会话：想聊什么 + 模型芯片平铺直选，选模型不再藏在 Alert 弹窗里
          <View style={styles.emptyChat}>
            <Text style={styles.emptyChatTitle}>你想聊点什么？</Text>
            {models.length > 0 ? (
              <>
                <Text style={styles.emptyChatHint}>点芯片选模型，选完直接开口说</Text>
                <View style={styles.chipWrap}>
                  {models.map(m => {
                    const on = loaded?.id === m.id;
                    const busy = chipLoading === m.id;
                    return (
                      <Pressable
                        key={m.id}
                        style={[styles.chip, on && styles.chipOn]}
                        disabled={busy || (!!chipLoading && !busy)}
                        onPress={() => pickChip(m.id)}>
                        {busy ? (
                          <ActivityIndicator size="small" color={C.accent} />
                        ) : (
                          <Text style={[styles.chipText, on && styles.chipTextOn]}>
                            {on ? '✅ ' : '🧠 '}
                            {shortModelName(m.id)}
                          </Text>
                        )}
                      </Pressable>
                    );
                  })}
                </View>
                {/* 第二行：工作区（干活目录）+ 运行时，OpenHands 同款布局 */}
                <View style={styles.chipWrap}>
                  <Pressable
                    style={[styles.chip, sesWs && styles.chipOn]}
                    onPress={pickWorkspace}>
                    <Text numberOfLines={1} style={[styles.chipText, sesWs && styles.chipTextOn]}>
                      {sesWs ? `📁 ${sesWs} ∨` : '📁 无工作区 ∨'}
                    </Text>
                  </Pressable>
                  <Pressable style={styles.chip} onPress={showTierInfo}>
                    <Text style={styles.chipText}>🖥 本地{tier ? ` · ${tier.tierLabel}` : ''}</Text>
                  </Pressable>
                </View>
              </>
            ) : (
              <>
                <Text style={styles.emptyChatHint}>还没有模型，先去挑一个下载</Text>
                <Pressable style={styles.emptyChatBtn} onPress={onGoModels}>
                  <Text style={styles.emptyChatBtnText}>📦 去模型页</Text>
                </Pressable>
              </>
            )}
            <Text style={styles.emptyChatFoot}>左上 ☰ 是历史会话列表</Text>
          </View>
        }
        renderItem={({item}) => (
          <View
            style={[
              styles.bubbleRow,
              item.role === 'user' ? styles.rowEnd : styles.rowStart,
            ]}>
            <MessageBubble
              role={item.role}
              content={item.content}
              attachments={item.attachments}
              onOpenAttachment={openAttachment}
              onToggleFold={() => {
                stickBottomRef.current = false;
              }}
              agentMode={agentOn}
            />
          </View>
        )}
      />
      {ctxLoad > 0.7 && (
        <View
          style={[
            styles.ctxBanner,
            ctxLoad > 0.9 && {backgroundColor: 'rgba(224,91,91,0.16)'},
          ]}>
          <Text style={styles.ctxText}>
            上下文水位 {Math.round(ctxLoad * 100)}%
            {ctxLoad > 0.9 ? ' · 快满了，模型开始变傻' : ' · 偏高'}
          </Text>
          <Pressable onPress={newChat} disabled={generating || isLoading()}>
            <Text style={[styles.ctxNew, (generating || isLoading()) && {opacity: 0.4}]}>新建 →</Text>
          </Pressable>
        </View>
      )}
      <View style={styles.composer}>
        {reviewTip ? <Text style={styles.reviewTip}>{reviewTip}</Text> : null}
        {attachments.length > 0 ? (
          <ScrollView horizontal style={styles.attRow} showsHorizontalScrollIndicator={false}>
            {attachments.map(a => (
              <View key={a.id} style={styles.attChipRow}>
                <Pressable style={styles.attChip} onPress={() => openAttachment(a)} hitSlop={4}
                  accessibilityLabel={`预览 ${a.name}`}>
                  <Text style={styles.attText} numberOfLines={1}>
                    {a.kind === 'image' ? '🖼' : a.kind === 'video' ? '🎬' : '📄'} {a.name} ↗
                  </Text>
                </Pressable>
                <Pressable style={styles.attDelBtn} onPress={() => removeAtt(a)} hitSlop={4}
                  accessibilityLabel={`移除 ${a.name}`}>
                  <Text style={styles.attDelText}>×</Text>
                </Pressable>
              </View>
            ))}
          </ScrollView>
        ) : null}
        <View style={styles.inputRowWrap}>
          {/* 从下往上滑出，贴＋上方左侧：多媒体在上，吊毛在下；点各自向右延伸 */}
          <Animated.View style={[styles.reviewSlide, {height: riseAnim}]}>
            <View style={styles.riseRows}>
              <View style={styles.riseRow}>
                <Pressable
                  style={[styles.diaoBtn, mediaMenu === 'media' && styles.riseBtnActive]}
                  onPress={onMediaPress}
                  hitSlop={6}>
                  <Text style={styles.diaoText}>多媒体</Text>
                </Pressable>
                <Animated.View style={[styles.reviewWrap, {width: mediaAnim}]}>
                  <Pressable style={styles.reviewBtn} onPress={() => pickMedia('camera')} hitSlop={6}>
                    <Text style={styles.reviewBtnText}>拍照</Text>
                  </Pressable>
                  <Pressable style={styles.reviewBtn} onPress={() => pickMedia('library')} hitSlop={6}>
                    <Text style={styles.reviewBtnText}>图库</Text>
                  </Pressable>
                  <Pressable style={styles.reviewBtn} onPress={() => pickMedia('file')} hitSlop={6}>
                    <Text style={styles.reviewBtnText}>文件</Text>
                  </Pressable>
                </Animated.View>
              </View>
              <View style={styles.riseRow}>
                <Pressable
                  style={[styles.diaoBtn, mediaMenu === 'review' && styles.riseBtnActive]}
                  onPress={onDiaoPress}
                  hitSlop={6}>
                  <Text style={styles.diaoText}>吊毛</Text>
                </Pressable>
                <Animated.View style={[styles.reviewWrap, {width: reviewAnim}]}>
                  <Pressable style={styles.reviewBtn} onPress={onReviewPress} hitSlop={6}>
                    <Text style={styles.reviewBtnText}>代码审查</Text>
                  </Pressable>
                </Animated.View>
              </View>
            </View>
          </Animated.View>
          <View style={styles.inputRow}>
            <Pressable
              style={[
                styles.plusBtn,
                reviewStage === 4 && {borderColor: C.warn, backgroundColor: '#332a18'},
                reviewStage === 4 && bangTapsRef.current >= 1 && {borderWidth: 2},
              ]}
              onPress={onPlusPress}
              hitSlop={6}
              accessibilityLabel={reviewStage === 4 ? '感叹号，退出代码审查' : '加号'}>
              <Text style={[styles.plusGlyph, reviewStage === 4 && styles.plusGlyphBang]}>
                {reviewStage === 4 ? '！' : reviewStage === 3 ? '…' : reviewStage >= 1 ? '×' : '＋'}
              </Text>
            </Pressable>
            <TextInput
              style={styles.input}
              placeholder={generating ? '它还在想 · 打字直接插话' : loaded ? '说点什么…' : '先去模型页加载'}
              placeholderTextColor={C.dim}
              value={input}
              onChangeText={setInput}
              multiline
              onSubmitEditing={onSendPress}
            />
            <Pressable
              style={[styles.sendBtn, (!input.trim() && attachments.length === 0) && {opacity: 0.4}]}
              onPress={onSendPress}>
              <Text style={styles.sendText}>➤</Text>
            </Pressable>
          </View>
        </View>
      </View>
    </View>
  );
}

// ==================== 模型页 ====================

const ModelsPage = React.memo(function ModelsPage({
  downloads,
  setDownloads,
  onOpenDrawer,
  active,
  loadedEpoch,
  onLoadedChange,
}: {
  downloads: DownloadTask[];
  setDownloads: React.Dispatch<React.SetStateAction<DownloadTask[]>>;
  onOpenDrawer: () => void;
  active: boolean; // 切回模型页时立刻重读加载态，盖住后台 restoreLastModel 完成的时间差
  loadedEpoch: number; // 聊天页芯片装卸后 +1，逼本页重渲染重读 getLoaded()
  onLoadedChange: () => void; // 本页装卸后通知聊天页同步
}): React.JSX.Element {
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [urlInput, setUrlInput] = useState('');
  const [removedPresets, setRemovedPresets] = useState<string[]>([]); // 左滑永久删除的预设
  const [source, setSource] = useState<'cn' | 'global'>('cn'); // 默认国内，切换存本地
  const [proxy, setProxyState] = useState<ProxyConfig>({
    enabled: false,
    host: '',
    port: 7890,
    user: '',
    pass: '',
  }); // http 代理：下载慢/连不上时挂 Clash 之类
  const [proxyExpanded, setProxyExpanded] = useState(false);
  // 端口单独用字符串态：删空就空着，不弹回 7890，改 1082 不用删删删
  const [proxyPortText, setProxyPortText] = useState('7890');
  const [proxyTesting, setProxyTesting] = useState(false);
  const [proxySaving, setProxySaving] = useState(false);
  const [tier, setTier] = useState<DeviceTier | null>(null); // 机型档位
  const [ctx4096, setCtx4096] = useState(false); // 4096 试验档开关，默认关
  const [busyId, setBusyId] = useState<string | null>(null);
  const [, tick] = useState(0);
  // 同步计数：连点「下载」在同一帧里不会绕过并发上限（state 要下一帧才更新）
  const downloadsRef = useRef(downloads);
  const lastDlProp = useRef(downloads);
  if (lastDlProp.current !== downloads) {
    lastDlProp.current = downloads;
    downloadsRef.current = downloads;
  }

  useEffect(() => {
    AsyncStorage.getItem(REMOVED_PRESETS_KEY)
      .then(v => v && setRemovedPresets(JSON.parse(v)))
      .catch(() => {});
    isCtx4096Enabled().then(setCtx4096);
  }, []);

  // 左滑删除预设：确认后永久从库里去掉（重装 App 才回来）
  const confirmRemovePreset = useCallback((p: Preset) => {
    Alert.alert('从模型库删除', `${p.name}\n\n删了就没了（除非重装 App），确定？`, [
      {text: '取消', style: 'cancel'},
      {
        text: '删除',
        style: 'destructive',
        onPress: () => {
          setRemovedPresets(prev => {
            const next = [...prev, p.url];
            AsyncStorage.setItem(REMOVED_PRESETS_KEY, JSON.stringify(next)).catch(() => {});
            return next;
          });
        },
      },
    ]);
  }, []);

  useEffect(() => {
    AsyncStorage.getItem('lmcp.source.v1').then(v => {
      if (v === 'global') {
        setSource('global');
      }
    });
    getProxy().then(cfg => {
      setProxyState(cfg);
      setProxyPortText(String(cfg.port));
    });
    getDeviceTier().then(setTier);
  }, []);

  /** 校验端口文本，合法返回数字，否则弹窗并回 null */
  const parseProxyPort = useCallback((): number | null => {
    const port = Number(proxyPortText.trim());
    if (!Number.isInteger(port) || port < 1 || port > 65535) {
      Alert.alert('端口不对', '端口填 1–65535 的数字，比如 1082');
      return null;
    }
    return port;
  }, [proxyPortText]);

  const saveProxyCfg = useCallback(async (next: ProxyConfig) => {
    if (proxySaving) return;
    const port = parseProxyPort();
    if (port === null) return;
    const cfg = {...next, port};
    setProxySaving(true);
    try {
      await setProxy(cfg); // 落库 + 同步原生
      setProxyState(cfg);
      Alert.alert(
        '已保存代理设置',
        cfg.enabled && cfg.host.trim()
          ? `${cfg.host.trim()}:${cfg.port} · 已启用，改完立即生效`
          : `${cfg.host.trim() || '未填主机'}:${cfg.port} · 当前直连`,
      );
    } catch (e) {
      Alert.alert('保存失败', e instanceof Error ? e.message : String(e));
    } finally {
      setProxySaving(false);
    }
  }, [parseProxyPort, proxySaving]);

  /** 老周 P2-C：开关静默保存（不弹「已保存」），并用 proxySaving 防连点用旧 enabled 算两次 */
  const toggleProxy = useCallback(async () => {
    if (proxySaving) return;
    const port = parseProxyPort();
    if (port === null) return;
    const cfg = {...proxy, enabled: !proxy.enabled, port};
    setProxySaving(true);
    try {
      await setProxy(cfg);
      setProxyState(cfg);
    } catch (e) {
      Alert.alert('保存失败', e instanceof Error ? e.message : String(e));
    } finally {
      setProxySaving(false);
    }
  }, [parseProxyPort, proxy, proxySaving]);

  /** 用当前填的代理实测一次外网连通性（不必先保存） */
  const testProxy = useCallback(async () => {
    const port = parseProxyPort();
    if (port === null) return;
    const cfg = {...proxy, port, enabled: true};
    if (!cfg.host.trim()) {
      Alert.alert('没填主机', '先填代理主机（如 127.0.0.1）再测');
      return;
    }
    setProxyTesting(true);
    const t0 = Date.now();
    try {
      const r = await nativeHttpRequest('https://api.github.com', 'GET', {}, '', cfg);
      Alert.alert(
        r.status >= 200 && r.status < 400 ? '代理通' : '代理有响应',
        `${cfg.host.trim()}:${cfg.port} → HTTP ${r.status} · ${Date.now() - t0}ms`,
      );
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (msg.includes('原生 HTTP 模块不可用')) {
        Alert.alert('测不了', '当前包没编进原生 HTTP 模块，无法实测连通性');
      } else {
        Alert.alert(
          '连不上 api.github.com',
          `${cfg.host.trim()}:${cfg.port}\n${msg}\n（这个代理可能只代理了模型下载域名）`,
        );
      }
    } finally {
      setProxyTesting(false);
    }
  }, [parseProxyPort, proxy]);

  const pickSource = useCallback((s: 'cn' | 'global') => {
    setSource(s);
    AsyncStorage.setItem('lmcp.source.v1', s);
  }, []);

  const refresh = useCallback(async () => {
    // 先扫描找回孤儿模型（文件在但注册表丢记录的），再读列表——自愈，不用手动点
    await rescanModels();
    setModels(await listModels());
    tick(t => t + 1);
  }, []);
  useEffect(() => {
    refresh();
  }, [refresh]);
  useEffect(() => {
    if (active) tick(t => t + 1); // 切回即刷加载态，不等后台 restore 的 1.2s+ 窗口
  }, [active, loadedEpoch]); // loadedEpoch 变化代表别的页面装卸了模型，顺带重读 getLoaded()

  const doDownload = useCallback(
    async (rawUrl: string, expectedSize?: number) => {
      // 并发上限：最多 3 个同时下（原生多 task 并行，注册表串行写防覆盖）
      if (downloadsRef.current.length >= MAX_PARALLEL_DOWNLOADS) {
        Alert.alert(
          '下载队列满了',
          `最多同时下 ${MAX_PARALLEL_DOWNLOADS} 个，等一个下完或点横幅上的 ✕ 取消再下`,
        );
        return;
      }
      const url = sourceUrl(rawUrl, source);
      if (!url) {
        Alert.alert('给个 URL', '粘贴 Hugging Face 的 GGUF 直链');
        return;
      }
      const name = url.split('/').pop() || url;
      const jobId = `dl-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      // 同步占位，连点同一帧也能挡住超额
      downloadsRef.current = [...downloadsRef.current, {id: jobId} as DownloadTask];
      // 横幅立刻出现：HEAD 探测最长 10 秒也要有反馈（探测期间这一项显示 ⏳）
      setDownloads(prev => [
        ...prev,
        {id: jobId, name, progress: 0, received: 0, total: expectedSize ?? 0, phase: 'probe'},
      ]);
      const drop = () => {
        downloadsRef.current = downloadsRef.current.filter(d => d.id !== jobId);
        setDownloads(prev => prev.filter(d => d.id !== jobId));
      };
      try {
        // 按机型档位守门：超过本机档位的模型先警告（探测不到就用预设的标称大小）
        const size = (await probeSize(url)) ?? expectedSize;
        const limit = tier?.maxModelBytes ?? 1.6 * 1024 ** 3;
        if (size && size > limit) {
          Alert.alert(
            '这个模型超出本机档位',
            `${fmtSize(size)}，超过你这台机器（${tier?.ramGB}GB 内存）建议的 ${fmtSize(limit)} 上限，大概率加载吃力或被系统杀掉。确定要下？`,
            [
              {text: '取消', style: 'cancel', onPress: drop},
              {text: '仍要下载', style: 'destructive', onPress: () => startDownload(url)},
            ],
          );
          return;
        }
        await startDownload(url);
      } catch (e) {
        if (!(e instanceof DownloadCancelledError)) {
          Alert.alert('下载失败', e instanceof Error ? e.message : String(e));
        }
        drop();
        refresh();
      }

      async function startDownload(u: string) {
        setDownloads(prev =>
          prev.map(d => (d.id === jobId ? {...d, phase: 'dl'} : d)),
        );
        try {
          await downloadModel(
            u,
            (p, received, total) => {
              setDownloads(prev =>
                prev.map(d =>
                  d.id === jobId ? {...d, progress: p, received, total, phase: 'dl'} : d,
                ),
              );
            },
            expectedSize,
            jobId,
          );
          Alert.alert('下载完成', `${name}\n可以去加载了`);
        } catch (e) {
          if (!(e instanceof DownloadCancelledError)) {
            Alert.alert('下载失败', e instanceof Error ? e.message : String(e));
          }
        } finally {
          drop();
          refresh(); // 成功/失败/取消都刷，模型列表永远新鲜
        }
      }
    },
    [source, refresh, tier, setDownloads],
  );

  // 点预设先看详情再决定下载：误触多一层确认，破甲/官方的代价写明白
  const showPresetDetail = useCallback(
    (p: Preset) => {
      const limit = tier?.maxModelBytes ?? 1.6 * 1024 ** 3;
      const tagLine = p.tags
        .map(t => (t === '破甲' ? '🔓破甲' : t === '越狱' ? '🔥越狱' : t === '思维链' ? '🧠思维链' : '✅官方'))
        .join(' · ');
      const repo = p.url.replace(/^https:\/\/[^/]+\//, '').split('/resolve/')[0];
      // 弹窗：标签/大小/来源在前，专属介绍放后面一行；通用套话全部删掉
      const body = [
        tagLine,
        `${fmtSize(p.sizeBytes)} · 适配本机（≤${fmtSize(limit)}）`,
        `来源：${repo}`,
        p.desc ? `📌 ${p.desc}` : null,
        `下载约 ${fmtSize(p.sizeBytes)} 流量，加载时占运行内存`,
      ]
        .filter((x): x is string => x !== null)
        .join('\n');
      Alert.alert(p.name, body, [
        {text: '取消', style: 'cancel'},
        {text: '下载', onPress: () => doDownload(p.url, p.sizeBytes)},
      ]);
    },
    [tier, doDownload],
  );

  const loadBusyRef = useRef(false); // 同步锁：连点两个不同模型的加载按钮不会同一帧放行两次
  const doLoad = useCallback(
    async (id: string) => {
      const begin = async () => {
        if (loadBusyRef.current) return;
        loadBusyRef.current = true;
        setBusyId(id);
        // 先让"加载中"画出来一帧再进原生重活——否则点击瞬间整屏冻结，像点了没反应
        await new Promise<void>(r => setTimeout(r, 50));
        try {
          // 加载参数按机型档位自动适配
          await loadModel(id, {nCtx: tier?.nCtx, threads: tier?.threads});
          tick(t => t + 1);
          onLoadedChange();
        } catch (e) {
          Alert.alert('加载失败', e instanceof Error ? e.message : String(e));
        } finally {
          loadBusyRef.current = false;
          setBusyId(null);
        }
      };
      // 内存一次只装得下一个：换模型 = 先卸旧的，明确告诉用户别让他懵
      const cur = getLoaded();
      if (cur && cur.id !== id) {
        Alert.alert('切换模型', `内存一次只能装一个，会先卸载「${cur.id}」再加载新模型`, [
          {text: '取消', style: 'cancel'},
          {text: '切换', onPress: () => begin()},
        ]);
        return;
      }
      await begin();
    },
    [tier, onLoadedChange],
  );

  const doUnload = useCallback(async () => {
    // loadBusyRef 同步锁：doLoad 的 50ms 前摇里点卸载不会先入队空转、又被随后加载翻盘
    if (loadBusyRef.current || isLoading()) return;
    loadBusyRef.current = true;
    setBusyId('unload');
    try {
      await unloadModel();
      tick(t => t + 1);
      onLoadedChange();
    } finally {
      loadBusyRef.current = false;
      setBusyId(null);
    }
  }, [onLoadedChange]);

  const doDelete = useCallback(
    (id: string) => {
      Alert.alert('删模型', `删除 ${id}？文件也会一起删`, [
        {text: '取消', style: 'cancel'},
        {
          text: '删',
          style: 'destructive',
          onPress: () => {
            deleteModel(id)
              .then(refresh)
              .catch(e => Alert.alert('删除失败', e instanceof Error ? e.message : String(e)));
          },
        },
      ]);
    },
    [refresh],
  );

  const loaded = getLoaded();

  return (
    <ScrollView style={styles.page} contentContainerStyle={styles.pageScroll}>
      <View style={styles.titleRow}>
        <Pressable style={styles.menuBtn} onPress={onOpenDrawer}>
          <Text style={styles.menuBtnText}>☰</Text>
        </Pressable>
        <Text style={styles.pageTitle}>📦 本地模型</Text>
      </View>
      <Text style={styles.pageHint}>
        GGUF 存在本机「文件」App 里，可见、可导出 · 离线可用
      </Text>

      {/* 下载源切换：国内/国外 */}
      <View style={styles.sourceRow}>
        <Text style={styles.sectionTitle}>下载源</Text>
        <View style={styles.sourceSwitch}>
          <Pressable
            style={[styles.sourceBtn, source === 'cn' && styles.sourceBtnOn]}
            onPress={() => pickSource('cn')}>
            <Text style={[styles.sourceBtnText, source === 'cn' && styles.sourceBtnTextOn]}>
              国内镜像
            </Text>
          </Pressable>
          <Pressable
            style={[styles.sourceBtn, source === 'global' && styles.sourceBtnOn]}
            onPress={() => pickSource('global')}>
            <Text
              style={[styles.sourceBtnText, source === 'global' && styles.sourceBtnTextOn]}>
              国外官方
            </Text>
          </Pressable>
        </View>
      </View>

      {/* HTTP 代理：下载慢/连不上时挂本机 Clash 的 http 端口 */}
      <Pressable
        style={styles.proxyHead}
        onPress={() => setProxyExpanded(v => !v)}>
        <Text style={styles.proxyHeadText}>
          {proxyExpanded ? '▾' : '▸'} 🔌 HTTP 代理
          {proxy.enabled && proxy.host ? ` · 已启用 ${proxy.host}:${proxy.port}` : ' · 关闭（直连）'}
        </Text>
      </Pressable>
      {proxyExpanded && (
        <View style={[styles.card, {marginTop: 0}]}>
          <Text style={styles.pageHint}>
            下载慢或连不上时填本机代理（如 Clash 的 127.0.0.1:7890），只走 http 代理；
            留空主机或关掉开关就是直连。改完立即生效。
          </Text>
          <Pressable
            style={styles.checkRow}
            onPress={toggleProxy}>
            <Text style={styles.checkMark}>{proxy.enabled ? '☑' : '☐'}</Text>
            <Text style={styles.checkLabel}>启用代理</Text>
          </Pressable>
          <View style={styles.proxyRow}>
            <TextInput
              style={[styles.input, {flex: 2}]}
              placeholder="主机 127.0.0.1"
              value={proxy.host}
              onChangeText={v => setProxyState({...proxy, host: v})}
              autoCapitalize="none"
              autoCorrect={false}
            />
            <TextInput
              style={[styles.input, {flex: 1}]}
              placeholder="端口 1082"
              value={proxyPortText}
              onChangeText={setProxyPortText}
              keyboardType="number-pad"
            />
          </View>
          <View style={styles.proxyRow}>
            <TextInput
              style={[styles.input, {flex: 1}]}
              placeholder="账号（可选）"
              value={proxy.user}
              onChangeText={v => setProxyState({...proxy, user: v})}
              autoCapitalize="none"
              autoCorrect={false}
            />
            <TextInput
              style={[styles.input, {flex: 1}]}
              placeholder="密码（可选）"
              value={proxy.pass}
              onChangeText={v => setProxyState({...proxy, pass: v})}
              secureTextEntry
              autoCapitalize="none"
              autoCorrect={false}
            />
          </View>
          <View style={styles.rowBtns}>
            <Pressable
              style={[styles.btn, styles.proxyBtn]}
              disabled={proxySaving}
              onPress={() => saveProxyCfg(proxy)}>
              <Text style={styles.btnText}>保存代理设置</Text>
            </Pressable>
            <Pressable
              style={[styles.btn, styles.proxyBtn]}
              disabled={proxyTesting}
              onPress={testProxy}>
              <Text style={styles.btnText}>
                {proxyTesting ? '测试中…' : '测试代理'}
              </Text>
            </Pressable>
          </View>
        </View>
      )}

      {/* 机型档位识别横幅 */}
      {tier && (
        <View style={[styles.card, {borderColor: C.ok}]}>
          <Text style={styles.modelName}>
            📱 {tier.model} · {tier.ramGB}GB 内存 · {tier.tierLabel}
          </Text>
          <Text style={styles.modelMeta}>
            建议 ≤{fmtSize(tier.maxModelBytes)} 的模型 · 上下文 {tier.nCtx}
            {Platform.OS === 'ios' && tier.nCtx > 2048 ? '（>1.4GB 降 2048）' : ''} · {tier.threads} 线程
          </Text>
          {Platform.OS === 'ios' && (
            <Text style={[styles.modelMeta, {color: C.warn}]}>
              本构建仅适配 iPhone 13 · 其他机型请自行编译源码
            </Text>
          )}
        </View>
      )}

      {/* 4096 试验档仅限 iOS 4GB 机：默认关（关着就是现在那版，行为一字不动）；
          Android 按物理内存档位直接跑 4096/8192，不露这个无关开关 */}
      {Platform.OS === 'ios' && (
        <View style={[styles.card, {borderColor: ctx4096 ? C.accent : C.panel2}]}>
          <Text style={styles.modelName}>🧪 4096 上下文试验档（{ctx4096 ? '已开' : '默认关'}）</Text>
          <Text style={styles.modelMeta}>
            当前已加载：{getLoaded()?.nCtx ?? '未加载'} · 仅 ≤1.55GiB 的 5 条轻量模型
            （混元 Q4_K_M 1.13GB / 两条 1.53GB / 1.52GB / 破甲 1.51GB）会开 4096，其余 5 条仍 2048。
            内存扛不住会自动退回 2048，不会硬崩。切换后需卸载并重新加载模型才生效。
          </Text>
          <View style={styles.rowBtns}>
            <Pressable
              style={[styles.btn, {backgroundColor: ctx4096 ? C.accent : C.panel2}]}
              onPress={() => {
                const next = !ctx4096;
                setCtx4096(next);
                setCtx4096Enabled(next);
                Alert.alert(
                  next ? '已开启 4096 试验档' : '已关闭，回到默认档',
                  next
                    ? '卸载并重新加载 ≤1.55GiB 的模型后生效；加载失败会自动退回 2048。'
                    : '卸载并重新加载模型后回到原来的 2048 / 3072。',
                );
              }}>
              <Text style={styles.btnText}>{ctx4096 ? '关闭试验档（回到默认）' : '开启 4096 试验档'}</Text>
            </Pressable>
          </View>
        </View>
      )}

      {models.length === 0 && (
        <View style={[styles.card, {alignItems: 'center'}]}>
          <Text style={{color: C.dim}}>还没有模型，先从下面选一个下载</Text>
        </View>
      )}

      {models.map(m => {
        const isLoaded = loaded?.id === m.id;
        return (
          <View key={m.id} style={styles.card}>
            <Text style={styles.modelName} numberOfLines={1}>
              {m.id}
            </Text>
            <Text style={styles.modelMeta}>
              {fmtSize(m.sizeBytes)} · {isLoaded ? '✅ 已加载' : '未加载'}
            </Text>
            <View style={styles.rowBtns}>
              {isLoaded ? (
                <Pressable
                  style={[styles.btn, {backgroundColor: C.panel2}]}
                  disabled={busyId !== null || isLoading()}
                  onPress={doUnload}>
                  <Text style={styles.btnText}>{busyId === 'unload' ? '卸载中' : '卸载'}</Text>
                </Pressable>
              ) : (
                <Pressable
                  style={[styles.btn, {backgroundColor: C.accent}]}
                  disabled={busyId !== null || isLoading()}
                  onPress={() => doLoad(m.id)}>
                  {busyId === m.id ? (
                    <View style={{flexDirection: 'row', alignItems: 'center', gap: 5}}>
                      <ActivityIndicator size="small" color="#fff" />
                      <Text style={styles.btnText}>加载中</Text>
                    </View>
                  ) : (
                    <Text style={styles.btnText}>加载</Text>
                  )}
                </Pressable>
              )}
              <Pressable
                style={[styles.btn, {backgroundColor: C.danger}, (busyId === m.id || isLoading()) && {opacity: 0.4}]}
                disabled={busyId === m.id || isLoading()}
                onPress={() => doDelete(m.id)}>
                <Text style={styles.btnText}>删除</Text>
              </Pressable>
            </View>
          </View>
        );
      })}

      {downloads.map(d => (
        <View key={d.id} style={[styles.card, {borderColor: C.accent}]}>
          <Text style={styles.modelName} numberOfLines={1}>
            {d.phase === 'probe' ? `⏳ ${d.name} · 探测文件大小…` : `⬇️ ${d.name}`}
          </Text>
          <View style={styles.progressTrack}>
            <View style={[styles.progressFill, {width: `${Math.max(3, Math.round(d.progress * 100))}%`}]} />
          </View>
          <Text style={styles.modelMeta}>
            {d.phase === 'probe'
              ? '正在连服务器问文件大小（最长 10 秒）'
              : `${(d.received / 1024 / 1024).toFixed(1)} MB${
                  d.total > 0 ? ` / ${(d.total / 1024 / 1024).toFixed(1)} MB` : ''
                }${d.progress > 0 ? ` · ${Math.round(d.progress * 100)}%` : ''}`}
          </Text>
        </View>
      ))}

      <Text style={styles.sectionTitle}>模型库（按你这台机器过滤，跑不动的直接不显示）</Text>
      <Text style={styles.pageHint}>
        官方＝原版带安全对齐 · 破甲＝abliterated 去除拒答 · 越狱＝uncensored
        彻底放开 · 思维链＝回答前先输出思考过程 · 预设卡左滑可永久删除（重装才回来）
      </Text>
      {(() => {
        const limit = tier?.maxModelBytes ?? 1.6 * 1024 ** 3;
        const shown = PRESETS.filter(p => p.sizeBytes <= limit && !removedPresets.includes(p.url));
        // 组内从大到小排（用户要求：大模型先亮出来）
        const official = shown.filter(p => p.tags.includes('官方')).sort((a, b) => b.sizeBytes - a.sizeBytes);
        const jailbroken = shown.filter(p => !p.tags.includes('官方')).sort((a, b) => b.sizeBytes - a.sizeBytes);
        // 卡片渲染：左滑弹确认 → 从库里永久删除（存 removedPresets，重装才恢复）
        const card = (p: Preset) => (
          <SwipeToRemove key={p.url} onRemoved={() => confirmRemovePreset(p)}>
            <Pressable
              style={[styles.card, {paddingVertical: 12}]}
              disabled={downloads.length >= MAX_PARALLEL_DOWNLOADS}
              onPress={() => showPresetDetail(p)}>
              <Text style={styles.modelName}>
                {p.name} · {fmtSize(p.sizeBytes)}
              </Text>
              <View style={styles.tagRow}>
                {p.tags.map(t => (
                  <View
                    key={t}
                    style={[
                      styles.tagChip,
                      t === '官方' && {backgroundColor: 'rgba(63,191,127,0.16)'},
                      (t === '破甲' || t === '越狱') && {backgroundColor: 'rgba(255,106,61,0.18)'},
                      t === '思维链' && {backgroundColor: 'rgba(224,161,63,0.18)'},
                    ]}>
                    <Text
                      style={[
                        styles.tagText,
                        t === '官方' && {color: C.ok},
                        (t === '破甲' || t === '越狱') && {color: C.accent},
                        t === '思维链' && {color: C.warn},
                      ]}>
                      {t === '破甲' ? `🔓${t}` : t === '越狱' ? `🔥${t}` : t === '思维链' ? `🧠${t}` : `✅${t}`}
                    </Text>
                  </View>
                ))}
              </View>
            </Pressable>
          </SwipeToRemove>
        );
        return (
          <>
            {official.length > 0 && (
              <Text style={styles.groupHead}>✅ 官方原版 · 带安全对齐，正常聊天用这些</Text>
            )}
            {official.map(card)}
            {jailbroken.length > 0 && (
              <Text style={styles.groupHead}>🔓 破甲 / 越狱 · 要解除拒答往下滑到这里</Text>
            )}
            {jailbroken.map(card)}
          </>
        );
      })()}

      <Text style={styles.sectionTitle}>自定义 GGUF（别人做的模型，能跑就能加）</Text>
      <TextInput
        style={[styles.input, {marginBottom: 10}]}
        placeholder="粘贴直链，如 https://.../my-model-Q4_K_M.gguf"
        placeholderTextColor={C.dim}
        value={urlInput}
        onChangeText={setUrlInput}
        autoCapitalize="none"
      />
      <Pressable
        style={[styles.btn, {backgroundColor: C.ok, marginBottom: 30}]}
        disabled={downloads.length >= MAX_PARALLEL_DOWNLOADS}
        onPress={() => {
          doDownload(urlInput.trim());
          setUrlInput('');
        }}>
        <Text style={styles.btnText}>下载</Text>
      </Pressable>
    </ScrollView>
  );
});

// ==================== MCP 页 ====================

// 自动连接只在 App 启动后第一次进 SET 页时跑（模块级标记，切页重挂载不重跑）
let mcpAutoTried = false;

const McpPage = React.memo(function McpPage({
  onOpenDrawer,
  onSessionsImported,
  active,
}: {
  onOpenDrawer: () => void;
  onSessionsImported: () => void; // 远程/本地导入带回会话后，抽屉列表要刷新
  active: boolean; // 三页 keep-alive 不卸载，切回本页时同步别处（聊天自动握手）改过的连接态
}): React.JSX.Element {
  const [servers, setServers] = useState<McpServer[]>([]);
  const [urlInput, setUrlInput] = useState('');
  const [tokenInput, setTokenInput] = useState('');
  const [nameInput, setNameInput] = useState('');
  const [toolMap, setToolMap] = useState<Record<string, McpTool[]>>({}); // 每个已连接服务器自己的工具列表，互不覆盖
  const [toolsOpenMap, setToolsOpenMap] = useState<Record<string, boolean>>({}); // 各工具区块开合
  const [busyCounts, setBusyCounts] = useState<Record<string, number>>({}); // 按服务器记忙碌计数：谁在连谁变「…」，其他卡片不跟着动
  const queueRef = useRef<Promise<void>>(Promise.resolve()); // 串行队列：自动重连/连接/断开/移除/调工具一个一个来
  const addBusyRef = useRef(false); // 添加服务器同步锁：同帧连点 addServer 会读两次旧列表，丢掉一条
  const [toolResult, setToolResult] = useState<string | null>(null);
  // 模型记忆：列表 + 输入框
  const [memories, setMemories] = useState<string[]>([]);
  const [memInput, setMemInput] = useState('');
  // 迁移勾选：导出/导入哪些内容
  const [bkServers, setBkServers] = useState(true);
  const [bkMemories, setBkMemories] = useState(true);
  const [bkSessions, setBkSessions] = useState(true);
  const [bkSource, setBkSource] = useState(true);
  // 远程导入地址
  const [remoteUrl, setRemoteUrl] = useState('');

  useEffect(() => {
    listMemories().then(setMemories);
  }, []);

  // 空态记忆卡：点卡片弹原生输入弹窗，记一条直接落库（不依赖 ref.focus 转发，100% 能点）
  const promptAddMemory = useCallback(() => {
    Alert.prompt(
      '教它记点东西',
      '比如：我叫吊毛，做量化交易',
      [
        {text: '取消', style: 'cancel'},
        {
          text: '记住',
          onPress: (t?: string) => {
            const v = (t || '').trim();
            if (!v) {
              return;
            }
            addMemory(v).then(setMemories);
          },
        },
      ],
      'plain-text',
    );
  }, []);

  const refresh = useCallback(async () => {
    const list = await listServers();
    setServers(list);
    // 聊天页 mcp_call 自动握手连上的服务器：持久层已落 connected + 工具缓存，
    // 但本页 toolMap 是内存态没有它——补一份轻量列表（只有名字，无 schema），
    // 卡片才显示「● 已连接 · N 个工具」，工具区块不开天窗
    setToolMap(prev => {
      const next = {...prev};
      for (const s of list) {
        if (isConnected(s) && s.tools?.length && !next[s.id]) {
          next[s.id] = s.tools.map(name => ({name}));
        }
      }
      return next;
    });
  }, []);
  useEffect(() => {
    refresh();
  }, [refresh]);
  useEffect(() => {
    if (active) refresh(); // 切回 SET 页同步聊天页自动握手的结果，不刷会一直显示旧的未连接
  }, [active, refresh]);

  // 引用计数：自动重连和手动点同一服务器时，两边不会互相提前抹掉忙碌态
  const markBusy = useCallback((id: string, on: boolean) => {
    setBusyCounts(prev => {
      const n = prev[id] ?? 0;
      const next = on ? n + 1 : Math.max(0, n - 1);
      if (next === n) return prev;
      const copy = {...prev};
      if (next === 0) delete copy[id];
      else copy[id] = next;
      return copy;
    });
  }, []);

  // 串行闸门：SET 页连接/断开/移除/调工具/自动重连全排一条队，任何时刻只跑一个；
  // 忙碌态按 id 记，点击哪个只有哪个变「…」，不会全局一起变。
  const runExclusive = useCallback(
    (id: string, fn: () => Promise<void>) => {
      markBusy(id, true);
      const job = queueRef.current
        .catch(() => {})
        .then(async () => {
          try {
            await fn();
          } finally {
            markBusy(id, false);
          }
        });
      queueRef.current = job;
      return job;
    },
    [markBusy],
  );

  // 自动连接：只自动连「上次成功连接过」的服务器，逐个静默握手（一个一个来）；
  // 从没连过 / 已断开的不动。成功刷工具缓存，失败汇总一个弹窗。
  useEffect(() => {
    if (mcpAutoTried) {
      return;
    }
    mcpAutoTried = true;
    runExclusive('__auto__', async () => {
      const list = await listServers();
      const toAuto = list.filter(s => s.autoRetry ?? isConnected(s)); // 只连「曾连过且没主动断开」的，旧数据按 connected 兼容
      const failed: string[] = [];
      // 串行：一个一个来，不并发（并发容易撞服务器限流/资源）
      for (const s of toAuto) {
        markBusy(s.id, true);
        try {
          const session = await connectServer(s);
          const tl = await listTools(session);
          setToolMap(prev => ({...prev, [s.id]: tl}));
          await updateServerTools(s.id, tl.map(t => t.name), toolHintsOf(tl), toolDescsOf(tl), toolArgsOf(tl), toolNotesOf(tl));
          await setServerConnected(s.id, true); // 重连成功把在线态补回来（上次失败清过），顺带把旧数据 promoted
        } catch {
          failed.push(s.name ? `${s.name}（${s.url}）` : s.url);
          // 只清「当前在线」态和工具缓存，autoRetry 保留：UI/花名册不撒谎，下次启动仍会自动重试
          await setServerConnected(s.id, false).catch(() => {});
          setToolMap(prev => {
            const next = {...prev};
            delete next[s.id];
            return next;
          });
        } finally {
          markBusy(s.id, false);
        }
      }
      await refresh();
      if (failed.length > 0) {
        Alert.alert(
          '自动连接失败',
          `这些服务器这次没连上：\n${failed.join('\n')}\n\n下次启动会自动重试；也可手动点连接看具体报错`,
        );
      }
    });
  }, [refresh, runExclusive, markBusy]);

  const doAdd = useCallback(async () => {
    if (addBusyRef.current) return; // 同步锁：连点只会进一个，第二个直接丢
    const url = urlInput.trim();
    if (!url) {
      return;
    }
    addBusyRef.current = true;
    try {
      setServers(await addServer(url, tokenInput.trim() || undefined, nameInput.trim() || undefined));
      setUrlInput('');
      setTokenInput('');
      setNameInput('');
    } catch (e) {
      Alert.alert('添加失败', e instanceof Error ? e.message : String(e));
    } finally {
      addBusyRef.current = false;
    }
  }, [urlInput, tokenInput, nameInput]);

  const doConnect = useCallback(
    async (server: McpServer) => {
      await runExclusive(server.id, async () => {
        setToolResult(null);
        try {
          const session = await connectServer(server);
          const tl = await listTools(session);
          setToolMap(prev => ({...prev, [server.id]: tl}));
          setToolsOpenMap(prev => ({...prev, [server.id]: false})); // 新连接默认收起
          // 缓存工具名 + 标记已连接：下次启动自动重连这个
          await updateServerTools(
            server.id,
            tl.map(t => t.name),
            toolHintsOf(tl),
            toolDescsOf(tl),
            toolArgsOf(tl),
            toolNotesOf(tl),
          );
          await setServerConnected(server.id, true);
          await refresh();
        } catch (e) {
          // 手动连接失败就清掉旧 connected 标记，避免 UI 显示未连接、花名册却还让模型以为能用
          await setServerConnected(server.id, false).catch(() => {});
          setToolMap(prev => {
            const next = {...prev};
            delete next[server.id];
            return next;
          });
          await refresh();
          Alert.alert(
            '连接失败',
            (e instanceof Error ? e.message : String(e)) +
              '\n\n确认是 Streamable HTTP 类型的 MCP 端点',
          );
        }
      });
    },
    [refresh, runExclusive],
  );

  // 断开：保留服务器配置，只取消连接状态、工具缓存和自动重连资格（下次启动不再自动连）
  const doDisconnect = useCallback(
    async (server: McpServer) => {
      await runExclusive(server.id, async () => {
        await setServerConnected(server.id, false);
        await setServerAutoRetry(server.id, false);
        setToolMap(prev => {
          const next = {...prev};
          delete next[server.id];
          return next;
        });
        setToolResult(null);
        await refresh();
      });
    },
    [refresh, runExclusive],
  );

  // 移除：同样受串行闸门保护，别和自动重连/别的连接并发写注册表
  const doRemove = useCallback(
    async (id: string) => {
      await runExclusive(id, async () => {
        await removeServer(id);
        setToolMap(prev => {
          const next = {...prev};
          delete next[id];
          return next;
        });
        await refresh();
      });
    },
    [refresh, runExclusive],
  );

  const doCall = useCallback(
    async (server: McpServer, tool: McpTool) => {
      // 用工具所属的那个服务器调（多个服务器都连着时不能用最后连接的那个）
      const needsSchemaArgs =
        tool.inputSchema &&
        typeof tool.inputSchema === 'object' &&
        Object.keys((tool.inputSchema as Record<string, unknown>).properties ?? {}).length > 0;
      // 轻量缓存工具（自动握手落库，只有名字没 schema）：持久层 toolHints 标了参数就照样弹框收，
      // 不然带必填参数的工具会被空 args 直接调、远端报错
      const idx = server.tools?.indexOf(tool.name) ?? -1;
      const hint = idx >= 0 ? server.toolHints?.[idx] ?? '' : '';
      const hintParams =
        !tool.inputSchema && hint.includes('（参数：')
          ? hint.slice(hint.indexOf('（参数：') + 4).replace('）', '').trim()
          : null;
      const needsArgs = !!needsSchemaArgs || !!hintParams;

      let args: Record<string, unknown> = {};
      if (needsArgs) {
        Alert.prompt(
          `调用 ${tool.name}`,
          hintParams
            ? `必填参数：${hintParams}。用 JSON 填，比如 {"${hintParams.split('、')[0]}":"填这里"}`
            : '参数用 JSON 填，比如 {"query":"hi"}',
          [
            {text: '取消', style: 'cancel'},
            {
              text: '调用',
              onPress: async (text?: string) => {
                try {
                  args = text ? JSON.parse(text) : {};
                } catch {
                  Alert.alert('JSON 格式不对');
                  return;
                }
                await runCall(tool, args);
              },
            },
          ],
        );
      } else {
        await runCall(tool, {});
      }

      async function runCall(t: McpTool, a: Record<string, unknown>) {
        await runExclusive(server.id, async () => {
          try {
            const session = await connectServer(server);
            const res = await callTool(session, t.name, a);
            setToolResult(
              `${t.name}\n${'—'.repeat(20)}\n${res.isError ? '⚠️ 工具返回错误：' : ''}${res.content}`,
            );
          } catch (e) {
            setToolResult(`${t.name}\n⚠️ ${e instanceof Error ? e.message : String(e)}`);
          }
        });
      }
    },
    [runExclusive],
  );

  const doAddMemory = useCallback(async () => {
    const t = memInput.trim();
    if (!t) {
      return;
    }
    try {
      setMemories(await addMemory(t));
      setMemInput('');
    } catch (e) {
      Alert.alert('保存失败', e instanceof Error ? e.message : String(e));
    }
  }, [memInput]);

  const doRemoveMemory = useCallback(async (idx: number) => {
    try {
      setMemories(await removeMemory(idx));
    } catch (e) {
      Alert.alert('删除失败', e instanceof Error ? e.message : String(e));
    }
  }, []);

  const doClearMemories = useCallback(() => {
    if (memories.length === 0) {
      return;
    }
    Alert.alert('清空记忆', `删掉全部 ${memories.length} 条？删了就没了`, [
      {text: '取消', style: 'cancel'},
      {text: '清空', style: 'destructive', onPress: () => clearMemories().then(setMemories)},
    ]);
  }, [memories]);

  const doExport = useCallback(async () => {
    try {
      await exportBackup({
        servers: bkServers,
        memories: bkMemories,
        sessions: bkSessions,
        source: bkSource,
      });
      Alert.alert(
        '导出成功',
        'lmcp-backup.json 已存到「我的 iPhone / lmcp」，传到新手机后放回同一位置点导入',
      );
    } catch (e) {
      Alert.alert('导出失败', e instanceof Error ? e.message : String(e));
    }
  }, [bkServers, bkMemories, bkSessions, bkSource]);

  const pickedLabel = [
    bkServers ? 'MCP 服务器' : null,
    bkMemories ? '模型记忆' : null,
    bkSessions ? '会话记录' : null,
    bkSource ? '下载源' : null,
  ]
    .filter(Boolean)
    .join('、');

  const doImport = useCallback(() => {
    if (!pickedLabel) {
      Alert.alert('一项都没勾', '勾上要迁移的内容再导');
      return;
    }
    Alert.alert('导入配置', `按勾选合并：${pickedLabel}（去重，不删现有数据）`, [
      {text: '取消', style: 'cancel'},
      {
        text: '导入',
        onPress: async () => {
          try {
            const r = await importBackup({
              servers: bkServers,
              memories: bkMemories,
              sessions: bkSessions,
              source: bkSource,
            });
            await refresh();
            listMemories().then(setMemories);
            onSessionsImported();
            Alert.alert(
              '导入完成',
              `记忆新增 ${r.memories} 条 · 服务器处理 ${r.servers} 个 · 会话写入 ${r.sessions} 条`,
            );
          } catch (e) {
            const logName = await writeErrorLog('本地导入', e, {勾选: pickedLabel});
            Alert.alert(
              '导入失败',
              logName
                ? `原因已存到「我的 iPhone / lmcp / logs / ${logName}」，去文件 App 看`
                : e instanceof Error
                  ? e.message
                  : String(e),
            );
          }
        },
      },
    ]);
  }, [refresh, pickedLabel, bkServers, bkMemories, bkSessions, bkSource, onSessionsImported]);

  const doImportRemote = useCallback(() => {
    const url = remoteUrl.trim();
    if (!url) {
      Alert.alert('给个地址', '备份 json 的直链，http/https 都行');
      return;
    }
    if (!pickedLabel) {
      Alert.alert('一项都没勾', '勾上要迁移的内容再导');
      return;
    }
    Alert.alert('远程导入', `从\n${url}\n按勾选合并：${pickedLabel}`, [
      {text: '取消', style: 'cancel'},
      {
        text: '导入',
        onPress: async () => {
          try {
            const r = await importBackupFromUrl(url, {
              servers: bkServers,
              memories: bkMemories,
              sessions: bkSessions,
              source: bkSource,
            });
            await refresh();
            listMemories().then(setMemories);
            onSessionsImported();
            Alert.alert(
              '导入完成',
              `记忆新增 ${r.memories} 条 · 服务器处理 ${r.servers} 个 · 会话写入 ${r.sessions} 条`,
            );
          } catch (e) {
            const logName = await writeErrorLog('远程导入', e, {
              勾选: pickedLabel,
              地址: url,
            });
            Alert.alert(
              '导入失败',
              logName
                ? `原因已存到「我的 iPhone / lmcp / logs / ${logName}」，去文件 App 看`
                : e instanceof Error
                  ? e.message
                  : String(e),
            );
          }
        },
      },
    ]);
  }, [
    remoteUrl,
    refresh,
    pickedLabel,
    bkServers,
    bkMemories,
    bkSessions,
    bkSource,
    onSessionsImported,
  ]);

  return (
    // 键盘弹出不挡下半屏按钮（之前记忆区"点不了"就是键盘盖住了按钮）
    <KeyboardAvoidingView
      style={{flex: 1}}
      behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
      <ScrollView
        style={styles.page}
        contentContainerStyle={styles.pageScroll}
        keyboardShouldPersistTaps="handled">
      <View style={styles.titleRow}>
        <Pressable style={styles.menuBtn} onPress={onOpenDrawer}>
          <Text style={styles.menuBtnText}>☰</Text>
        </Pressable>
        <Text style={styles.pageTitle}>⚙️ SET</Text>
      </View>
      <Text style={styles.pageHint}>MCP 工具 · 模型记忆 · 迁移</Text>

      {servers.map((s, idx) => (
        <View key={s.id} style={styles.card}>
          <Text style={styles.modelName} numberOfLines={1}>
            {idx + 1}. {s.name ? `🏷️ ${s.name}` : s.url}
          </Text>
          {s.name ? (
            <Text style={styles.modelMeta} numberOfLines={1}>
              {s.url}
            </Text>
          ) : null}
          {toolMap[s.id] ? (
            <Text style={[styles.modelMeta, {color: C.ok}]}>
              ● 已连接 · {toolMap[s.id].length} 个工具
            </Text>
          ) : (
            <Text style={styles.modelMeta}>○ 未连接</Text>
          )}
          <View style={styles.rowBtns}>
            {(() => {
              const cardBusy = (busyCounts[s.id] ?? 0) > 0;
              return (
                <>
                  <Pressable
                    style={[
                      styles.btn,
                      {backgroundColor: toolMap[s.id] ? C.panel2 : C.accent},
                      cardBusy && {opacity: 0.6},
                    ]}
                    disabled={cardBusy || !!toolMap[s.id]}
                    onPress={() => doConnect(s)}>
                    <Text style={styles.btnText}>
                      {toolMap[s.id] ? '已连接' : cardBusy ? '连接中…' : '连接'}
                    </Text>
                  </Pressable>
                  {toolMap[s.id] ? (
                    <Pressable
                      style={[styles.btn, {backgroundColor: C.warn}, cardBusy && {opacity: 0.4}]}
                      disabled={cardBusy}
                      onPress={() => doDisconnect(s)}>
                      <Text style={styles.btnText}>断开</Text>
                    </Pressable>
                  ) : null}
                  <Pressable
                    style={[styles.btn, {backgroundColor: C.danger}, cardBusy && {opacity: 0.4}]}
                    disabled={cardBusy}
                    onPress={() => doRemove(s.id)}>
                    <Text style={styles.btnText}>移除</Text>
                  </Pressable>
                </>
              );
            })()}
          </View>
        </View>
      ))}

      <TextInput
        style={[styles.input, {marginBottom: 8}]}
        placeholder="标签（可选），比如：1号"
        placeholderTextColor={C.dim}
        value={nameInput}
        onChangeText={setNameInput}
      />
      <TextInput
        style={[styles.input, {marginBottom: 8}]}
        placeholder="https://your-server.com/mcp"
        placeholderTextColor={C.dim}
        value={urlInput}
        onChangeText={setUrlInput}
        autoCapitalize="none"
      />
      <TextInput
        style={[styles.input, {marginBottom: 10}]}
        placeholder="Token（可选）"
        placeholderTextColor={C.dim}
        value={tokenInput}
        onChangeText={setTokenInput}
        autoCapitalize="none"
        secureTextEntry
      />
      <Pressable style={[styles.btn, {backgroundColor: C.ok, marginBottom: 16}]} onPress={doAdd}>
        <Text style={styles.btnText}>添加服务器</Text>
      </Pressable>

      {servers.filter(s => toolMap[s.id]).map((s, i) => {
        const tl = toolMap[s.id];
        const open = toolsOpenMap[s.id] ?? false;
        const label = s.name || s.url;
        return (
          <View key={s.id} style={styles.card}>
            {/* 每个已连接服务器一个区块，带序号：1. 工具(13) / 2. 工具(13) */}
            <Pressable
              style={styles.toolHeader}
              onPress={() => setToolsOpenMap(prev => ({...prev, [s.id]: !open}))}>
              <Text style={styles.sectionTitle}>
                {i + 1}. 🔧 工具（{tl.length}）· {label}
              </Text>
              <Text style={styles.toolChevron}>{open ? '▾' : '▸'}</Text>
            </Pressable>
            {open && (
              <>
                {tl.length === 0 && <Text style={{color: C.dim}}>这个服务器没暴露工具</Text>}
                {tl.map(t => (
                  <Pressable key={t.name} style={styles.toolRow} onPress={() => doCall(s, t)}>
                    <Text style={styles.modelName}>{t.name}</Text>
                    {t.description ? (
                      <Text style={styles.modelMeta} numberOfLines={2}>
                        {t.description}
                      </Text>
                    ) : null}
                  </Pressable>
                ))}
              </>
            )}
          </View>
        );
      })}

      {toolResult && (
        <View style={[styles.card, {borderColor: C.accent}]}>
          <Text style={styles.resultText}>{toolResult}</Text>
        </View>
      )}

      {/* 模型记忆管理：聊天时自动注入 system prompt */}
      <Text style={styles.sectionTitle}>🧠 模型记忆（跨对话记住的事）</Text>
      <Text style={styles.pageHint}>
        写在里的事，每次聊天都会自动告诉模型 · 全存本机
      </Text>
      {memories.length === 0 ? (
        // 空态卡片回来了：点击直接弹原生输入弹窗记一条（旧版"点击聚焦下面输入框"的转发
        // 在新架构下哑火，用户点不动，改成 Alert.prompt 100% 能用）
        <Pressable style={styles.card} onPress={promptAddMemory}>
          <Text style={{color: C.dim}}>空空如也，点这里教它记点东西</Text>
        </Pressable>
      ) : (
        memories.map((m, i) => (
          <View key={`${i}-${m.slice(0, 12)}`} style={styles.card}>
            <View style={styles.memRow}>
              <Text style={styles.memText}>{m}</Text>
              <Pressable
                style={styles.memDel}
                hitSlop={10}
                onPress={() => doRemoveMemory(i)}>
                <Text style={{color: C.danger, fontSize: 16}}>✕</Text>
              </Pressable>
            </View>
          </View>
        ))
      )}
      <TextInput
        style={[styles.input, {marginBottom: 8}]}
        placeholder="比如：我叫吊毛，是干量化交易的"
        placeholderTextColor={C.dim}
        value={memInput}
        onChangeText={setMemInput}
        multiline
      />
      <View style={styles.rowBtns}>
        <Pressable
          style={[styles.btn, {backgroundColor: C.ok}, !memInput.trim() && {opacity: 0.4}]}
          disabled={!memInput.trim()}
          onPress={doAddMemory}>
          <Text style={styles.btnText}>记住这条</Text>
        </Pressable>
        <Pressable
          style={[styles.btn, {backgroundColor: C.danger}, memories.length === 0 && {opacity: 0.4}]}
          disabled={memories.length === 0}
          onPress={doClearMemories}>
          <Text style={styles.btnText}>批量清空</Text>
        </Pressable>
      </View>

      {/* 配置迁移：勾选要迁移的内容（模型文件不迁移，新手机重新下） */}
      <Text style={styles.sectionTitle}>📤 迁移（换新手机）</Text>
      <Text style={styles.pageHint}>
        勾上要迁移的内容 → 导出成 lmcp-backup.json（存到「我的 iPhone / lmcp」）→
        传到新手机放回同一位置 → 点导入。模型文件不迁移。
      </Text>
      {(
        [
          ['MCP 服务器（标签/token/工具）', bkServers, setBkServers],
          ['模型记忆', bkMemories, setBkMemories],
          ['会话记录（含工作区绑定）', bkSessions, setBkSessions],
          ['下载源设置', bkSource, setBkSource],
        ] as Array<[string, boolean, (v: boolean) => void]>
      ).map(([label, on, set]) => (
        <Pressable key={label} style={styles.checkRow} onPress={() => set(!on)}>
          <Text style={styles.checkMark}>{on ? '☑' : '☐'}</Text>
          <Text style={styles.checkLabel}>{label}</Text>
        </Pressable>
      ))}
      <View style={styles.rowBtns}>
        <Pressable style={[styles.btn, {backgroundColor: C.accent}]} onPress={doExport}>
          <Text style={styles.btnText}>导出勾选项</Text>
        </Pressable>
        <Pressable style={[styles.btn, {backgroundColor: C.panel2}]} onPress={doImport}>
          <Text style={styles.btnText}>导入勾选项</Text>
        </Pressable>
      </View>

      {/* 远程导入：备份 json 的直链 */}
      <Text style={styles.sectionTitle}>🌐 远程导入</Text>
      <TextInput
        style={[styles.input, {marginBottom: 8}]}
        placeholder="备份 json 的直链，如 https://.../lmcp-backup.json"
        placeholderTextColor={C.dim}
        value={remoteUrl}
        onChangeText={setRemoteUrl}
        autoCapitalize="none"
      />
      <Pressable
        style={[styles.btn, {backgroundColor: C.ok, marginBottom: 30}, !remoteUrl.trim() && {opacity: 0.4}]}
        disabled={!remoteUrl.trim()}
        onPress={doImportRemote}>
        <Text style={styles.btnText}>从地址导入（按勾选）</Text>
      </Pressable>
      <View style={{height: 30}} />
      </ScrollView>
    </KeyboardAvoidingView>
  );
});

// ==================== 样式 ====================

const styles = StyleSheet.create({
  root: {flex: 1, backgroundColor: C.bg},
  body: {flex: 1},

  // keep-alive 页面宿主：常驻不卸载，非活动页整体隐藏
  pageHost: {flex: 1},
  pageHidden: {display: 'none'},

  // 底部页签（导航归底部，抽屉专职会话管理）
  tabbar: {
    flexDirection: 'row',
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: C.line,
    backgroundColor: C.panel,
  },
  tab: {flex: 1, alignItems: 'center', paddingVertical: 12},
  tabActive: {backgroundColor: C.panel2},
  tabText: {color: C.dim, fontSize: 14},
  tabTextActive: {color: C.accent, fontWeight: '700'},

  // 抽屉：会话列表
  drawerHead: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 8,
    marginBottom: 10,
  },
  drawerNewBtn: {
    backgroundColor: C.accent,
    borderRadius: 9,
    paddingVertical: 7,
    paddingHorizontal: 14,
  },
  drawerNewText: {color: '#fff', fontSize: 13, fontWeight: '700'},
  sesList: {flex: 1},
  sesRow: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: C.panel2,
    borderRadius: 10,
    padding: 10,
    marginBottom: 8,
  },
  sesMain: {flex: 1, marginRight: 6},
  sesTitle: {color: C.text, fontSize: 14, lineHeight: 19},
  sesTime: {color: C.dim, fontSize: 11, marginTop: 3},
  sesDel: {paddingHorizontal: 6, paddingVertical: 4},
  sesDelText: {color: C.dim, fontSize: 15},

  // 空会话引导卡（OpenHands 式：大标题 + 模型芯片直选）
  emptyChat: {
    alignItems: 'center',
    paddingVertical: 40,
  },
  emptyChatTitle: {color: C.text, fontSize: 20, fontWeight: '800'},
  emptyChatHint: {color: C.dim, fontSize: 13, marginTop: 8, textAlign: 'center'},
  emptyChatBtn: {
    backgroundColor: C.accent,
    borderRadius: 10,
    paddingVertical: 10,
    paddingHorizontal: 22,
    marginTop: 18,
  },
  emptyChatBtnText: {color: '#fff', fontSize: 14, fontWeight: '700'},
  emptyChatFoot: {color: C.dim, fontSize: 11, marginTop: 26},
  // 模型芯片行：平铺可点，选中高亮
  chipWrap: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'center',
    gap: 8,
    marginTop: 16,
    paddingHorizontal: 8,
  },
  chip: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: C.panel,
    borderWidth: 1,
    borderColor: C.line,
    borderRadius: 16,
    paddingVertical: 7,
    paddingHorizontal: 12,
    minHeight: 32,
  },
  chipOn: {backgroundColor: 'rgba(255,106,61,0.16)', borderColor: C.accent},
  chipText: {color: C.dim, fontSize: 13, fontWeight: '600'},
  chipTextOn: {color: C.accent, fontWeight: '800'},

  // 模型库标签章（官方/破甲/越狱/思维链）
  tagRow: {flexDirection: 'row', flexWrap: 'wrap', marginTop: 6},
  tagChip: {borderRadius: 6, paddingHorizontal: 8, paddingVertical: 2, marginRight: 6, marginTop: 2},
  tagText: {fontSize: 11, fontWeight: '700'},

  // 左侧抽屉（OpenHands 风）
  drawerMask: {
    position: 'absolute',
    left: 0,
    right: 0,
    top: 0,
    bottom: 0,
    backgroundColor: '#000',
  },
  drawer: {
    position: 'absolute',
    left: 0,
    top: 0,
    bottom: 0,
    width: 260,
    backgroundColor: C.panel,
    borderRightWidth: StyleSheet.hairlineWidth,
    borderRightColor: C.line,
    paddingHorizontal: 12,
  },
  drawerTitle: {color: C.text, fontSize: 22, fontWeight: '800', paddingHorizontal: 8},
  drawerHint: {color: C.dim, fontSize: 12, paddingHorizontal: 8, marginTop: 2, marginBottom: 18},
  drawerItem: {
    paddingVertical: 13,
    paddingHorizontal: 12,
    borderRadius: 10,
    marginBottom: 4,
  },
  drawerItemActive: {backgroundColor: C.panel2},
  drawerItemText: {color: C.dim, fontSize: 15, fontWeight: '600'},
  drawerItemTextActive: {color: C.accent},
  drawerFoot: {
    color: C.dim,
    fontSize: 11,
    paddingHorizontal: 8,
    marginTop: 'auto',
    marginBottom: 16,
  },

  // 汉堡按钮 + 页面标题行
  menuBtn: {
    width: 36,
    height: 36,
    borderRadius: 9,
    backgroundColor: C.panel2,
    alignItems: 'center',
    justifyContent: 'center',
  },
  menuBtnText: {color: C.text, fontSize: 17},
  titleRow: {flexDirection: 'row', alignItems: 'center', gap: 10, marginBottom: 6},
  headerLeft: {flexDirection: 'row', alignItems: 'center', gap: 10, flex: 1, marginRight: 8},
  headerRight: {flexDirection: 'row', gap: 8},

  page: {flex: 1, backgroundColor: C.bg},
  pageScroll: {padding: 16},
  pageHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: C.line,
  },
  pageTitle: {color: C.text, fontSize: 17, fontWeight: '700'},
  pageHint: {color: C.dim, fontSize: 12, marginBottom: 14},
  sectionTitle: {color: C.dim, fontSize: 13, fontWeight: '700', marginVertical: 10},
  // 模型库分组小节头（官方在前 / 破甲在后）
  groupHead: {
    color: C.dim,
    fontSize: 12,
    fontWeight: '700',
    marginTop: 14,
    marginBottom: 6,
  },

  stopBtn: {
    backgroundColor: C.danger,
    paddingHorizontal: 14,
    paddingVertical: 6,
    borderRadius: 8,
  },
  stopText: {color: '#fff', fontSize: 13},

  chatList: {padding: 16, paddingBottom: 30},
  bubbleRow: {flexDirection: 'row', marginVertical: 4},
  rowEnd: {justifyContent: 'flex-end'},
  rowStart: {justifyContent: 'flex-start'},
  bubble: {maxWidth: '82%', borderRadius: 14, paddingHorizontal: 12, paddingVertical: 9},
  bubbleUser: {
    backgroundColor: C.accent,
    borderRadius: 14,
    paddingHorizontal: 12,
    paddingVertical: 9,
    maxWidth: '82%',
  },
  bubbleAi: {
    backgroundColor: C.panel2,
    borderRadius: 14,
    paddingHorizontal: 12,
    paddingVertical: 9,
    maxWidth: '82%',
  },
  thinkHeader: {
    backgroundColor: 'rgba(255,106,61,0.14)',
    borderRadius: 8,
    paddingHorizontal: 8,
    paddingVertical: 6,
    marginBottom: 6,
    alignSelf: 'flex-start',
  },
  thinkHeaderText: {color: C.dim, fontSize: 12},
  thinkText: {color: C.dim, fontSize: 13, lineHeight: 19, marginBottom: 6},
  bubbleText: {color: C.text, fontSize: 15, lineHeight: 21},
  // 已发送附件缩略图：点一下走系统 Quick Look 全屏放大/播放/预览
  msgAttList: {flexDirection: 'row', flexWrap: 'wrap', gap: 6, marginBottom: 8},
  msgAttTile: {
    width: 96,
    backgroundColor: C.panel2,
    borderRadius: 10,
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: 'rgba(0,0,0,0.25)',
  },
  msgAttImg: {width: 94, height: 94, backgroundColor: C.panel},
  msgAttIconBox: {width: 94, height: 94, alignItems: 'center', justifyContent: 'center'},
  msgAttIcon: {fontSize: 34},
  msgAttName: {color: C.text, fontSize: 10.5, paddingHorizontal: 5, paddingTop: 3},
  msgAttZoom: {color: C.dim, fontSize: 10, paddingHorizontal: 5, paddingBottom: 4},

  inputRow: {
    flexDirection: 'row',
    alignItems: 'flex-end',
    padding: 10,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: C.line,
  },
  input: {
    flex: 1,
    backgroundColor: C.panel2,
    color: C.text,
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 10,
    fontSize: 15,
    maxHeight: 100,
  },
  sendBtn: {
    marginLeft: 8,
    backgroundColor: C.accent,
    borderRadius: 12,
    width: 42,
    height: 42,
    alignItems: 'center',
    justifyContent: 'center',
  },
  sendText: {color: '#fff', fontSize: 18},

  // ---- 三级彩蛋：＋ / 吊毛 / 代码审查 ----
  composer: {position: 'relative'},
  reviewTip: {
    alignSelf: 'flex-start',
    maxWidth: '92%',
    backgroundColor: C.panel2,
    borderWidth: 1,
    borderColor: C.line,
    borderRadius: 10,
    paddingHorizontal: 11,
    paddingVertical: 6,
    color: C.warn,
    fontSize: 11.5,
    marginBottom: 6,
  },
  inputRowWrap: {position: 'relative'},
  attRow: {maxHeight: 38, marginBottom: 6},
  attChipRow: {flexDirection: 'row', alignItems: 'center', marginRight: 6},
  attChip: {
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 10,
    backgroundColor: C.panel2,
    borderWidth: 1,
    borderColor: C.line,
    maxWidth: 180,
  },
  attText: {color: C.text, fontSize: 12},
  attDelBtn: {
    width: 24,
    height: 28,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: C.panel2,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: C.line,
    marginLeft: 3,
  },
  attDelText: {color: C.dim, fontSize: 16},
  reviewSlide: {
    position: 'absolute',
    left: 0,
    bottom: '100%',
    overflow: 'hidden',
  },
  riseRows: {gap: 6},
  riseRow: {flexDirection: 'row', alignItems: 'center', gap: 6, height: 42},
  riseBtnActive: {borderColor: C.warn},
  diaoBtn: {
    height: 42,
    paddingHorizontal: 12,
    backgroundColor: C.panel2,
    borderWidth: 1,
    borderColor: C.line,
    borderRadius: 12,
    alignItems: 'center',
    justifyContent: 'center',
  },
  diaoText: {color: C.text, fontSize: 14, letterSpacing: 1},
  reviewWrap: {height: 42, flexDirection: 'row', alignItems: 'center', gap: 6, overflow: 'hidden'},
  reviewBtn: {
    height: 42,
    paddingHorizontal: 12,
    backgroundColor: C.panel2,
    borderWidth: 1,
    borderColor: C.line,
    borderRadius: 12,
    alignItems: 'center',
    justifyContent: 'center',
  },
  reviewBtnText: {color: C.warn, fontSize: 14, letterSpacing: 1},
  plusBtn: {
    width: 42,
    height: 42,
    marginRight: 8,
    borderRadius: 12,
    backgroundColor: C.panel2,
    borderWidth: 1,
    borderColor: C.line,
    alignItems: 'center',
    justifyContent: 'center',
  },
  plusGlyph: {color: C.text, fontSize: 22, lineHeight: 26},
  plusGlyphBang: {color: C.warn, fontWeight: '700'},

  card: {
    backgroundColor: C.panel,
    borderRadius: 12,
    padding: 14,
    marginBottom: 10,
    borderWidth: 1,
    borderColor: C.line,
  },
  modelName: {color: C.text, fontSize: 14, fontWeight: '600'},
  modelMeta: {color: C.dim, fontSize: 12, marginTop: 3},
  rowBtns: {flexDirection: 'row', marginTop: 10, gap: 8},
  btn: {
    paddingVertical: 8,
    paddingHorizontal: 18,
    borderRadius: 9,
    alignItems: 'center',
    justifyContent: 'center',
    minHeight: 36,
  },
  btnText: {color: '#fff', fontSize: 14, fontWeight: '600'},
  toolHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  toolChevron: {color: C.dim, fontSize: 16},
  toolRow: {
    paddingVertical: 10,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: C.line,
  },
  progressTrack: {
    height: 6,
    backgroundColor: C.panel2,
    borderRadius: 3,
    marginTop: 8,
    overflow: 'hidden',
  },
  progressFill: {height: 6, backgroundColor: C.accent},
  resultText: {color: C.text, fontSize: 13, lineHeight: 19},

  sourceRow: {flexDirection: 'row', alignItems: 'center', marginBottom: 12},
  sourceSwitch: {flexDirection: 'row', backgroundColor: C.panel2, borderRadius: 10, padding: 3, marginLeft: 10},
  sourceBtn: {paddingVertical: 7, paddingHorizontal: 16, borderRadius: 8},
  sourceBtnOn: {backgroundColor: C.ok}, // 选中用绿，避开主题橙（橙色撞色，用户钦点）
  sourceBtnText: {color: C.dim, fontSize: 13},
  sourceBtnTextOn: {color: '#fff', fontWeight: '700'},

  memRow: {flexDirection: 'row', alignItems: 'flex-start'},
  memText: {color: C.text, fontSize: 14, lineHeight: 20, flex: 1},
  memDel: {marginLeft: 10, paddingHorizontal: 4, paddingTop: 1},

  checkRow: {flexDirection: 'row', alignItems: 'center', paddingVertical: 7},
  checkMark: {color: C.accent, fontSize: 18, marginRight: 10},
  checkLabel: {color: C.text, fontSize: 14},

  proxyHead: {paddingVertical: 10},
  proxyHeadText: {color: C.text, fontSize: 13, fontWeight: '600'},
  proxyRow: {flexDirection: 'row', gap: 8, marginBottom: 8},
  proxyBtn: {flex: 1},

  ctxBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 14,
    paddingVertical: 8,
    backgroundColor: 'rgba(224,161,63,0.14)',
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: C.line,
  },
  ctxText: {color: C.warn, fontSize: 12},
  ctxNew: {color: C.accent, fontSize: 13, fontWeight: '700'},

  globalDl: {
    // flex 占位：在 body 顶部挤页面，不再 absolute 盖住聊天输入框
    // 最多 3 个并发任务，限高后内部可滚，绝不吃掉整个屏幕
    marginHorizontal: 12,
    marginTop: 6,
    maxHeight: 132,
    backgroundColor: C.panel,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: C.accent,
    padding: 8,
    overflow: 'hidden',
  },
  globalDlItem: {paddingVertical: 5},
  globalDlIcon: {fontSize: 12},
  globalDlRow: {flexDirection: 'row', alignItems: 'center', gap: 8},
  globalDlText: {color: C.text, fontSize: 12, flex: 1},
  globalDlCancel: {paddingHorizontal: 6, paddingVertical: 2},
  globalDlCancelText: {color: C.danger, fontSize: 14, fontWeight: '700'},
  globalDlTrack: {
    height: 5,
    backgroundColor: C.panel2,
    borderRadius: 3,
    marginTop: 6,
    overflow: 'hidden',
  },
  globalDlFill: {height: 5, backgroundColor: C.accent},
});
