/**
 * 会话存储：每个会话一个 JSON 文件，落在文件 App 可见的 chats/ 目录
 * （我的 iPhone / lmcp / chats），跟归档 txt 同住一处。
 * 上限 30 条，超了挤掉最旧的（连文件一起删）。
 * 旧版存在 AsyncStorage，首读时自动迁移（迁移成功才清旧 key，失败下次再试）。
 */
import RNFS from 'react-native-fs';
import AsyncStorage from '@react-native-async-storage/async-storage';
import type {MediaAttachment} from './media';

export interface SessionBubble {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  attachments?: MediaAttachment[]; // 已发附件：重开会话也能点开放大看
}

export interface ChatSession {
  id: string;
  title: string; // 首条用户消息前 24 字
  createdAt: number;
  updatedAt: number;
  bubbles: SessionBubble[];
  workspace?: string | null; // 工作区：绑定的目录名（文档目录 workspace/ 下的文件夹），null/缺省 = 纯聊天
}

export const SESSIONS_KEY = 'lmcp.sessions.v1'; // 旧 AsyncStorage key，仅迁移用
const CHATS_DIR = `${RNFS.DocumentDirectoryPath}/chats`;
const MAX_SESSIONS = 30;
const MAX_TOMBSTONES = 200;

function sesFile(id: string): string {
  return `${CHATS_DIR}/${id}.json`;
}

async function ensureDir(): Promise<void> {
  if (!(await RNFS.exists(CHATS_DIR))) {
    await RNFS.mkdir(CHATS_DIR);
  }
}

// 内存里的「会话 id → updatedAt」清单，启动时由 loadSessions 填充，
// 之后每次 upsert/remove 同步维护，让 30 条上限在运行时也生效（原来只靠 loadSessions 裁剪）。
const sessionMeta = new Map<string, number>();
// 删除墓碑：只挡 800ms 防抖落库里已捕获的旧快照，不按时间戳比较（避免未来时间戳/同毫秒绕过）。
// 不在 loadSessions 里清：备份导入/导出触发全量读盘时墓碑仍有效；显式导入走 force 绕过。
const deletedIds = new Set<string>();
// 当前正在聊的会话 id：裁剪时保护它，防备份导入 bring in 更多新会话时把长聊未落库的当前会话挤掉
let pinnedId: string | null = null;
export function setPinnedSession(id: string | null): void {
  pinnedId = id;
}

function rememberDeleted(id: string): void {
  deletedIds.delete(id);
  deletedIds.add(id);
  while (deletedIds.size > MAX_TOMBSTONES) {
    const oldest = deletedIds.values().next().value;
    if (oldest === undefined) break;
    deletedIds.delete(oldest);
  }
}

/** 超 30 条挤掉最旧的（连文件一起删），返回被挤掉的 id 供调用方同步 state */
async function pruneOverLimit(): Promise<string[]> {
  if (sessionMeta.size <= MAX_SESSIONS) return [];
  const sorted = [...sessionMeta.entries()]
    .filter(([id]) => id !== pinnedId)
    .sort((a, b) => b[1] - a[1]);
  const pruned = sorted.slice(MAX_SESSIONS);
  for (const [id] of pruned) {
    sessionMeta.delete(id);
    // 必须 await：跟后续同 id 写入/读盘串行，防止删文件与写文件交叉
    await RNFS.unlink(sesFile(id)).catch(() => {});
  }
  return pruned.map(([id]) => id);
}

async function readSessionsFromDisk(): Promise<ChatSession[]> {
  try {
    // 旧版 AsyncStorage 迁移：读到就逐条落文件，全落完才清旧 key
    const raw = await AsyncStorage.getItem(SESSIONS_KEY);
    if (raw) {
      try {
        const arr: ChatSession[] = JSON.parse(raw);
        if (Array.isArray(arr) && arr.length > 0) {
          await ensureDir();
          for (const s of arr) {
            if (s?.id && Array.isArray(s.bubbles)) {
              await RNFS.writeFile(sesFile(s.id), JSON.stringify(s, null, 2), 'utf8');
            }
          }
        }
        AsyncStorage.removeItem(SESSIONS_KEY).catch(() => {});
      } catch {
        // 迁移失败不动旧 key，下次启动再试
      }
    }
    if (!(await RNFS.exists(CHATS_DIR))) {
      sessionMeta.clear();
      return [];
    }
    const items = await RNFS.readDir(CHATS_DIR);
    const list: ChatSession[] = [];
    for (const it of items) {
      if (!it.name.endsWith('.json')) {
        continue; // txt 归档等别的文件不掺和
      }
      try {
        const ses = JSON.parse(await RNFS.readFile(it.path, 'utf8')) as ChatSession;
        if (ses?.id && Array.isArray(ses.bubbles)) {
          list.push(ses);
        }
      } catch {
        // 单个文件坏了不拖累全局
      }
    }
    list.sort((a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0));
    // 超限挤掉最旧的（连文件一起删，跟旧行为一致）
    if (list.length > MAX_SESSIONS) {
      for (const s of list.slice(MAX_SESSIONS)) {
        await RNFS.unlink(sesFile(s.id)).catch(() => {});
      }
      list.length = MAX_SESSIONS;
    }
    sessionMeta.clear();
    for (const s of list) {
      sessionMeta.set(s.id, s.updatedAt ?? 0);
    }
    return list;
  } catch {
    // 读盘失败别留着旧清单，免得后续 upsert 按脱节的 sessionMeta 误裁
    sessionMeta.clear();
    return [];
  }
}

// 写操作串行队列：防抖落库的 upsert 还在飞时删会话，若并发执行，
// upsert 会在 remove 之后写回刚删的会话文件，删掉的会话又活过来。
// 读盘也进队列：迁移、超量裁剪、墓碑判断都跟写操作串行，不交叉。
let writeQueue: Promise<unknown> = Promise.resolve();
function enqueueWrite<T>(fn: () => Promise<T>): Promise<T> {
  const task = writeQueue.then(fn, fn);
  writeQueue = task.then(
    () => undefined,
    () => undefined,
  );
  return task;
}

/** 全量读盘（进写队列，与落库/删除串行） */
export function loadSessions(): Promise<ChatSession[]> {
  return enqueueWrite(readSessionsFromDisk);
}

/** 会话列表按最近更新排序（写入/删除后由调用方局部更新 state，不必全量重读磁盘） */
export function sortSessions(list: ChatSession[]): ChatSession[] {
  return [...list].sort((a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0));
}

export type UpsertResult = {
  saved: boolean;
  pruned: string[];
  reason: null | 'deleted' | 'write_failed';
};

/** 新增或更新一条会话（只写这一个文件；列表由调用方局部合并，避免全量重读 30 份 JSON） */
export function upsertSession(
  ses: ChatSession,
  opts?: {force?: boolean},
): Promise<UpsertResult> {
  return enqueueWrite(async () => {
    // 显式备份导入用 force 绕过墓碑；常规防抖落库被墓碑挡住则拒写
    if (!opts?.force && deletedIds.has(ses.id)) {
      return {saved: false, pruned: [], reason: 'deleted'};
    }
    try {
      await ensureDir();
      await RNFS.writeFile(sesFile(ses.id), JSON.stringify(ses, null, 2), 'utf8');
    } catch {
      // 落盘失败让调用方别把这条合并进 state，避免「列表有、重启没」
      return {saved: false, pruned: [], reason: 'write_failed'};
    }
    // 写盘成功 = 磁盘上已是这份会话的最新版本，清墓碑：
    // 否则备份 force 恢复后，同 id 的常规防抖落库会被旧墓碑一直拒写（恢复的会话聊不了）。
    deletedIds.delete(ses.id);
    sessionMeta.set(ses.id, ses.updatedAt ?? 0);
    return {saved: true, pruned: await pruneOverLimit(), reason: null};
  });
}

export function removeSession(id: string): Promise<void> {
  return enqueueWrite(async () => {
    rememberDeleted(id);
    sessionMeta.delete(id);
    try {
      await RNFS.unlink(sesFile(id));
    } catch {
      // 文件不在就当删成功
    }
  });
}
