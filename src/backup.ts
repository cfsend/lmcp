/**
 * 配置迁移：导出 / 导入（换新手机用）
 * 内容：MCP 服务器（标签/token）+ 模型记忆 + 会话记录 + 下载源设置
 * 不含模型文件——几个 GB 的东西走不了这条小路，模型到了新手机重新下。
 * v2：会话记录进备份（ChatSession[]，含工作区绑定）；记忆/会话已文件化，导入走文件层。
 * 旧 v1 备份文件（无会话字段）也能导入。
 */
import AsyncStorage from '@react-native-async-storage/async-storage';
import RNFS from 'react-native-fs';
import {listServers, mergeServers, type McpServer} from './mcp';
import {listMemories, saveMemories} from './memory';
import {loadSessions, upsertSession, type ChatSession} from './sessions';

const BACKUP_FILE = `${RNFS.DocumentDirectoryPath}/lmcp-backup.json`;
const SOURCE_KEY = 'lmcp.source.v1';

export interface BackupData {
  version: 1 | 2;
  exportedAt: string;
  memories: string[] | null; // null = 导出/导入时未勾选
  servers: McpServer[] | null;
  sessions: ChatSession[] | null; // v2 起，v1 备份没有这个字段
  source: string | null;
}

/** 勾选项：决定导出/导入哪些内容 */
export interface BackupOptions {
  servers: boolean;
  memories: boolean;
  sessions: boolean;
  source: boolean;
}

const DEFAULT_OPTS: BackupOptions = {servers: true, memories: true, sessions: true, source: true};

/** 按勾选导出配置到文件 App 可见的位置（我的 iPhone / lmcp / lmcp-backup.json） */
export async function exportBackup(opts?: Partial<BackupOptions>): Promise<string> {
  const o = {...DEFAULT_OPTS, ...opts};
  const data: BackupData = {
    version: 2,
    exportedAt: new Date().toISOString(),
    memories: o.memories ? await listMemories() : null,
    servers: o.servers ? await listServers() : null,
    sessions: o.sessions ? await loadSessions() : null,
    source: o.source ? await AsyncStorage.getItem(SOURCE_KEY) : null,
  };
  await RNFS.writeFile(BACKUP_FILE, JSON.stringify(data, null, 2), 'utf8');
  return BACKUP_FILE;
}

/** 把备份数据按勾选应用到本机（合并，不删现有数据） */
async function applyBackupData(
  data: BackupData,
  o: BackupOptions,
): Promise<{memories: number; servers: number; sessions: number}> {
  let memAdded = 0;
  let serverCount = 0;
  let sesCount = 0;

  // 记忆：去重追加（勾了才有）
  if (o.memories && data.memories) {
    const oldMems = await listMemories();
    const memSet = new Set(oldMems);
    const added = data.memories.filter(m => m && !memSet.has(m));
    await saveMemories([...oldMems, ...added]);
    memAdded = added.length;
  }

  // 服务器：按 url 去重合并（勾了才有）。走 mcp.ts 的串行队列，
  // 不再自己直写 SERVERS_KEY，免得和并发的 addServer / 连接标记互相覆盖
  if (o.servers && data.servers) {
    serverCount = await mergeServers(data.servers);
  }

  // 会话：按 id 去重合并，本机 updatedAt 更新的赢（导入不覆盖新数据）（勾了才有）
  if (o.sessions && data.sessions) {
    const byId = new Map((await loadSessions()).map(s => [s.id, s]));
    for (const s of data.sessions) {
      if (!s?.id || !Array.isArray(s.bubbles)) {
        continue;
      }
      const exist = byId.get(s.id);
      if (!exist || (s.updatedAt ?? 0) > (exist.updatedAt ?? 0)) {
        // 显式导入用 force 绕过删除墓碑（换机恢复不该被本机墓碑静默拒写）
        const r = await upsertSession(s, {force: true});
        if (r.saved) {
          byId.set(s.id, s);
          sesCount++;
        }
      }
    }
  }

  // 下载源（勾了才有）
  if (o.source && data.source === 'cn') {
    await AsyncStorage.setItem(SOURCE_KEY, 'cn');
  } else if (o.source && data.source === 'global') {
    await AsyncStorage.setItem(SOURCE_KEY, 'global');
  }
  return {memories: memAdded, servers: serverCount, sessions: sesCount};
}

/** 解析备份 JSON，校验版本；解析失败给能看懂的人话 */
function parseBackup(raw: string): BackupData {
  let data: BackupData;
  try {
    data = JSON.parse(raw) as BackupData;
  } catch {
    throw new Error(
      '拿到的内容不是备份 JSON（八成是个网页/登录页/404 页），确认填的是 lmcp-backup.json 的直链',
    );
  }
  if (!data || (data.version !== 1 && data.version !== 2)) {
    throw new Error('备份文件版本不对（要 version: 1/2），重新导一份');
  }
  return data;
}

/** 从本地 lmcp-backup.json 按勾选导入 */
export async function importBackup(
  opts?: Partial<BackupOptions>,
): Promise<{memories: number; servers: number; sessions: number}> {
  const o = {...DEFAULT_OPTS, ...opts};
  if (!(await RNFS.exists(BACKUP_FILE))) {
    throw new Error('lmcp 文件夹里没找到 lmcp-backup.json，先把导出的文件放回去');
  }
  const raw = await RNFS.readFile(BACKUP_FILE, 'utf8');
  return applyBackupData(parseBackup(raw), o);
}

/** 从远程地址（直链）按勾选导入：把备份 json 放服务器/网盘，填 URL 拉下来 */
export async function importBackupFromUrl(
  url: string,
  opts?: Partial<BackupOptions>,
): Promise<{memories: number; servers: number; sessions: number}> {
  const o = {...DEFAULT_OPTS, ...opts};
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`远程地址返回 HTTP ${res.status}`);
  }
  const raw = await res.text();
  return applyBackupData(parseBackup(raw), o);
}
