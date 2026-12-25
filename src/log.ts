/**
 * 轻量诊断日志：写到文件 App 可见的 logs/lmcp.log（我的 iPhone / lmcp / logs）。
 * 目的：卡退（jetsam / native 异常）时留下最后现场，方便把文件拖出来定位。
 *
 * 设计约束（日志自己不能把 4GB 机搞崩）：
 * - 只记错误与关键状态，不记对话正文、token、密钥；单条截断 2KB
 * - 内存缓冲最多 64 条，1.5s 或关键事件立即刷盘；写盘串行，不并发 append
 * - 单文件 512KB 滚动成 lmcp.prev.log，最多留 2 份（总 ≤ 1MB）
 * - 任何写盘失败静默吞，绝不因为日志抛错影响 App
 *
 * 坑位速查（真机排障：把 logs/lmcp.log 拖出来，grep '\[pit\]' lmcp.log）
 * 每行格式 [时间] [W] [pit] <坑名> step=N ...，只记指标不记正文/密钥。
 * 现场截图 + 这条日志一对，就能定位撞了哪道刹车：
 *   坑名              | 现象（截图特征）                    | 触发位置 / 处理
 *   -----------------|------------------------------------|--------------------------------
 *   think_unclosed    | 气泡只剩「💭 思考中」、回答找不到     | App.tsx 步边界补 </think>，防后续工具块被吞
 *   answer_wrapped    | 2B 自造 <answer> 裹工具 JSON         | src/agent.ts parseStrictToolCall 兜底执行
 *   dialect_call      | 2B 自造 <core_get> 标签 / <tool> 里 name 填成远程工具名 | src/agent.ts 只翻译协议壳补 mcp_call（按上下文定 server）
 *   roster_recite     | 整段复述工具清单、却没真执行           | src/agent.ts 整表复述刹车，防误执行清单第一行
 *   sample_recite     | 复述真样例块后收摊                   | App.tsx agent 循环样例复述刹车
 *   rule_fold         | 满屏「根据规则…」被折进「思考过程」   | App.tsx paint 背书折叠 + looksLikeRuleRecitation
 *   obs_regression    | 正文里冒出 OBSERVATION / 旧失败结果   | App.tsx !call 分支，标注「没真正执行新工具」
 *   empty_bubble      | 收起「思考过程」后气泡一片空白        | App.tsx finally 折叠保底，补一句可见说明
 *   repeat_call       | ⚠️ 同一个工具调用连着出现多次         | App.tsx recentCalls 窗口 8，第 3 次同 sig 停
 *   same_fail         | ⚠️ 同一个错误连续 3 次                | App.tsx sameFailStreak 刹车
 *   history_trimmed   | 长背书不回灌，防越滚越胖              | App.tsx 观察回灌瘦身（>=600 字命中复读特征）
 *   stalled           | ⚠️ 连续 3 步都没能成功调通工具        | App.tsx 跨步停滞刹车，治原地打转
 * 配合 agent_step / gen_start / gen_end / agent_finally 里的 step / promptChars / outChars / accChars 看预算与脚步。
 */
import RNFS from 'react-native-fs';

const LOG_DIR = `${RNFS.DocumentDirectoryPath}/logs`;
const LOG_FILE = `${LOG_DIR}/lmcp.log`;
const PREV_FILE = `${LOG_DIR}/lmcp.prev.log`;
const MAX_BYTES = 512 * 1024;
const MAX_BUFFER = 64;
const FLUSH_MS = 1500;
const MAX_MSG = 2000;
// 关键节点立刻落盘：jetsam 杀进程不留缓冲时间，等 1.5s 定时就丢了
const FLUSH_TAGS = new Set([
  'boot', 'model_load', 'model_release', 'model_restore', 'gen_start', 'gen_end', 'agent_step', 'agent_finally', 'js_fatal',
  'confirm_dismissed', 'bg_pause', 'bg_recover', 'pit',
]);

export type LogLevel = 'I' | 'W' | 'E';

let buf: string[] = [];
let timer: ReturnType<typeof setTimeout> | null = null;
let dirReady = false;
let chain: Promise<void> = Promise.resolve();
let installed = false;

function fmt(level: LogLevel, tag: string, msg: string): string {
  const safe = msg.length > MAX_MSG ? `${msg.slice(0, MAX_MSG)}…[truncated]` : msg;
  return `[${new Date().toISOString()}] [${level}] [${tag}] ${safe.replace(/\r?\n/g, ' ⏎ ')}`;
}

function errText(e: unknown): string {
  if (e instanceof Error) {
    return `${e.message}${e.stack ? ` | ${e.stack.slice(0, 1200)}` : ''}`;
  }
  return String(e);
}

/** 记一条日志；E 级和关键事件会自动尽快落盘 */
export function writeLog(level: LogLevel, tag: string, msg: string): void {
  try {
    buf.push(fmt(level, tag, msg));
    if (buf.length > MAX_BUFFER) buf.splice(0, buf.length - MAX_BUFFER);
    if (level === 'E' || FLUSH_TAGS.has(tag) || buf.length >= 16) {
      flushLogs();
    } else if (!timer) {
      timer = setTimeout(() => {
        timer = null;
        flushLogs();
      }, FLUSH_MS);
    }
  } catch {
    // 日志永不抛错
  }
}

export function logInfo(tag: string, msg: string): void {
  writeLog('I', tag, msg);
}

export function logWarn(tag: string, msg: string): void {
  writeLog('W', tag, msg);
}

export function logError(tag: string, e: unknown, extra = ''): void {
  writeLog('E', tag, `${extra ? `${extra} | ` : ''}${errText(e)}`);
}

/** 强制刷盘；返回 Promise 供切后台 / 加载前等待 */
export function flushLogs(): Promise<void> {
  if (timer) {
    clearTimeout(timer);
    timer = null;
  }
  if (buf.length === 0) return chain;
  const lines = buf.join('\n') + '\n';
  buf = [];
  chain = chain.then(async () => {
    try {
      if (!dirReady) {
        if (!(await RNFS.exists(LOG_DIR))) await RNFS.mkdir(LOG_DIR);
        dirReady = true;
      }
      // 滚动：当前文件超限时，把旧的挪到 prev（只留两份）
      try {
        const st = await RNFS.stat(LOG_FILE);
        if (Number(st.size) > MAX_BYTES) {
          await RNFS.unlink(PREV_FILE).catch(() => {});
          await RNFS.moveFile(LOG_FILE, PREV_FILE).catch(() => {});
        }
      } catch {
        // 文件不存在 = 首次写，正常
      }
      await RNFS.appendFile(LOG_FILE, lines, 'utf8');
    } catch {
      // 用户在文件 App 里删掉 logs/ 时 dirReady 会过期，复位后重试一次，别让日志永久停摆
      dirReady = false;
      try {
        if (!(await RNFS.exists(LOG_DIR))) await RNFS.mkdir(LOG_DIR);
        dirReady = true;
        await RNFS.appendFile(LOG_FILE, lines, 'utf8');
      } catch {
        // 真写不进去（磁盘满等）静默吞
      }
    }
  });
  return chain;
}

type GlobalErrorHandler = (error: unknown, isFatal?: boolean) => void;

declare const ErrorUtils:
  | {
      getGlobalHandler?: () => GlobalErrorHandler;
      setGlobalHandler?: (fn: GlobalErrorHandler) => void;
    }
  | undefined;

/** 安装全局 JS 异常钩子（只装一次），捕获后立刻刷盘再交给 RN 原 handler */
export function installLogHandler(): void {
  if (installed) return;
  installed = true;
  try {
    if (typeof ErrorUtils !== 'undefined' && ErrorUtils?.setGlobalHandler) {
      const prev = ErrorUtils.getGlobalHandler?.();
      ErrorUtils.setGlobalHandler((error, isFatal) => {
        writeLog('E', 'js_fatal', `${isFatal ? 'FATAL ' : ''}${errText(error)}`);
        flushLogs();
        prev?.(error, isFatal);
      });
    }
  } catch {
    // 装不上不挡启动
  }
}
