/**
 * 模型记忆：跨对话的长期记忆条目
 * 存文件（mem/memories.json，文件 App 可见），聊天时注入 system prompt，
 * 让本地模型"记得你"——没有云端，记忆全在手机里。
 * 旧版存在 AsyncStorage，首读时自动迁移到文件（迁移成功才清旧 key，失败下次再试）。
 */
import RNFS from 'react-native-fs';
import AsyncStorage from '@react-native-async-storage/async-storage';
import {estimateTokens} from './llm';

export const MEM_KEY = 'lmcp.memories.v1'; // 旧 AsyncStorage key，仅迁移用
const MEM_DIR = `${RNFS.DocumentDirectoryPath}/mem`;
const MEM_FILE = `${MEM_DIR}/memories.json`;

/** 把记忆列表落盘（导出/导入也走这里写） */
export async function saveMemories(list: string[]): Promise<void> {
  if (!(await RNFS.exists(MEM_DIR))) {
    await RNFS.mkdir(MEM_DIR);
  }
  await RNFS.writeFile(MEM_FILE, JSON.stringify(list, null, 2), 'utf8');
}

export async function listMemories(): Promise<string[]> {
  try {
    if (!(await RNFS.exists(MEM_FILE))) {
      // 旧版 AsyncStorage 迁移：读到就落文件，落盘成功才清旧 key
      const raw = await AsyncStorage.getItem(MEM_KEY);
      const arr: unknown = raw ? JSON.parse(raw) : [];
      const list = Array.isArray(arr)
        ? (arr as unknown[]).filter((x): x is string => typeof x === 'string')
        : [];
      await saveMemories(list);
      AsyncStorage.removeItem(MEM_KEY).catch(() => {});
      return list;
    }
    const raw = await RNFS.readFile(MEM_FILE, 'utf8');
    const arr: unknown = JSON.parse(raw);
    return Array.isArray(arr)
      ? (arr as unknown[]).filter((x): x is string => typeof x === 'string')
      : [];
  } catch {
    return [];
  }
}

/** 加一条记忆，返回新列表 */
export async function addMemory(text: string): Promise<string[]> {
  const t = text.trim();
  if (!t) return listMemories();
  const list = await listMemories();
  list.push(t);
  await saveMemories(list);
  return list;
}

/** 按下标删一条，返回新列表 */
export async function removeMemory(index: number): Promise<string[]> {
  const list = await listMemories();
  list.splice(index, 1);
  await saveMemories(list);
  return list;
}

/** 清空全部记忆，返回新列表 */
export async function clearMemories(): Promise<string[]> {
  await saveMemories([]);
  return [];
}

/**
 * 把记忆拼成 system prompt 片段。
 * 没有记忆返回 null（聊天时不注入，省上下文）。
 * budgetTokens 为注入上限（老周 P1-2）：按序保留塞得下的条目，超预算就截断，
 * 落盘数据一条不动；默认 Infinity 向后兼容。
 */
export function buildMemoryPrompt(memories: string[], budgetTokens = Infinity): string | null {
  if (memories.length === 0) return null;
  const intro =
    '以下是长期记忆（普通条目是关于用户的信息；「mcp 技巧：」开头的条目是已调通的 MCP 调用套路，' +
    '同类需求直接照抄，别重新试错）：\n';
  const lines: string[] = [];
  let used = estimateTokens(intro);
  for (let i = 0; i < memories.length; i++) {
    const line = `${i + 1}. ${memories[i]}`;
    const cost = estimateTokens(line) + 1;
    if (used + cost > budgetTokens) break;
    lines.push(line);
    used += cost;
  }
  return lines.length ? intro + lines.join('\n') : null;
}
