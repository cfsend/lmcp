/**
 * 本地模型管理：下载 GGUF / 加载 / 卸载 / 切换
 * 引擎：llama.rn（llama.cpp 的 RN 桥，PocketPal 同款）
 * 模型注册表存 AsyncStorage，权重文件存 App 文档目录
 */
import { initLlama, type LlamaContext } from 'llama.rn';
import {Platform} from 'react-native';
import RNFS from 'react-native-fs';
import AsyncStorage from '@react-native-async-storage/async-storage';
import {
  hasNativeDownloader,
  nativeStart,
  nativeProgress,
  nativeCancel,
} from './proxy';
import {logError, logInfo, logWarn} from './log';

export interface ModelRecord {
  id: string; // 用文件名当 id
  url: string; // 下载来源
  file: string; // 本地绝对路径
  sizeBytes: number;
  addedAt: number;
}

export interface LoadedModel {
  id: string;
  context: LlamaContext;
  nCtx: number; // 实际生效的上下文长度（大模型会被压到 2048，水位估算须跟它对齐）
  vision: boolean; // 同目录找到 mmproj 并成功启用多模态时为 true
}

export type MediaBlock =
  | {type: 'image_url'; image_url: {url: string}}
  | {type: 'video_url'; video_url: {url: string}};

const REG_KEY = 'lmcp.models.v1';
const LAST_LOADED_KEY = 'lmcp.lastLoaded.v1'; // 上次加载的模型 id，进程被 jetsam 后据此自动恢复
const CTX4096_KEY = 'lmcp.ctx4096.experiment'; // 4096 试验档开关，默认关，不动现有 2048/3072 行为
const CTX4096_FAILED_KEY = 'lmcp.ctx4096.failed.v1'; // 4096 试崩过的模型 id，防 jetsam 后自动恢复再探形成死循环
const CTX4096_MAX_BYTES = 1.55 * 1024 ** 3; // 只给 ≤1.55GiB 放开（1.13/1.51/1.52/1.53）；更大的继续 2048 保命
const MODELS_DIR = `${RNFS.DocumentDirectoryPath}/models`;

export async function isCtx4096Enabled(): Promise<boolean> {
  return (await AsyncStorage.getItem(CTX4096_KEY).catch(() => null)) === '1';
}

export async function setCtx4096Enabled(on: boolean): Promise<void> {
  await AsyncStorage.setItem(CTX4096_KEY, on ? '1' : '0').catch(() => {});
  // 用户显式重新开启试验档 = 愿意再试一次，清掉失败黑名单；关闭时保留，
  // 免得 4096 探测被 SIGKILL 后，下次启动 restoreLastModel 又探 4096 陷入崩溃循环
  if (on) await AsyncStorage.removeItem(CTX4096_FAILED_KEY).catch(() => {});
}

async function isCtx4096Failed(id: string): Promise<boolean> {
  const raw = await AsyncStorage.getItem(CTX4096_FAILED_KEY).catch(() => null);
  if (!raw) return false;
  try {
    const arr: unknown = JSON.parse(raw);
    return Array.isArray(arr) && arr.includes(id);
  } catch {
    return false;
  }
}

async function markCtx4096Failed(id: string): Promise<void> {
  const raw = await AsyncStorage.getItem(CTX4096_FAILED_KEY).catch(() => null);
  let arr: string[] = [];
  try {
    const parsed: unknown = JSON.parse(raw || '[]');
    if (Array.isArray(parsed)) arr = parsed.filter((x): x is string => typeof x === 'string');
  } catch {
    arr = [];
  }
  if (!arr.includes(id)) arr.push(id);
  await AsyncStorage.setItem(CTX4096_FAILED_KEY, JSON.stringify(arr)).catch(() => {});
}

/** 确保模型目录存在 */
export async function ensureModelsDir(): Promise<void> {
  const exists = await RNFS.exists(MODELS_DIR);
  if (!exists) {
    await RNFS.mkdir(MODELS_DIR);
  }
}

/** 读注册表 */
export async function listModels(): Promise<ModelRecord[]> {
  try {
    const raw = await AsyncStorage.getItem(REG_KEY);
    if (!raw) return [];
    const arr: ModelRecord[] = JSON.parse(raw);
    // 清理已被用户手动删文件的记录
    const alive: ModelRecord[] = [];
    for (const m of arr) {
      if (await RNFS.exists(m.file)) alive.push(m);
    }
    if (alive.length !== arr.length) {
      await AsyncStorage.setItem(REG_KEY, JSON.stringify(alive));
    }
    return alive;
  } catch {
    return [];
  }
}

// 注册表写串行化：并发下载完成时多个 writeFile 会互相覆盖，排队写保住每个人的记录
let regChain: Promise<unknown> = Promise.resolve();
async function saveRegistry(models: ModelRecord[]): Promise<void> {
  const run = regChain.then(() => AsyncStorage.setItem(REG_KEY, JSON.stringify(models)));
  regChain = run.catch(() => {});
  await run;
}

/** 注册一条模型记录（读-改-写整体进串行队列，防并发覆盖） */
async function registerModel(record: ModelRecord): Promise<void> {
  const run = regChain.then(async () => {
    const raw = await AsyncStorage.getItem(REG_KEY);
    const arr: ModelRecord[] = raw ? JSON.parse(raw) : [];
    if (!arr.some(m => m.id === record.id)) {
      arr.push(record);
    }
    await AsyncStorage.setItem(REG_KEY, JSON.stringify(arr));
  });
  regChain = run.catch(() => {});
  await run;
}

// 被用户取消的 jobId：原生 cancel 可能早于 job 注册（jobId 刚生成还没 startDownload），
// 这时原生侧 cancel 找不到 job、不会改 state，轮询会永远等。JS 侧也记一笔兜底。
const cancelledJobs = new Set<string>();

/** 用户点「取消」：JS 记忆 + 原生断连，轮询两条路都能收尾 */
export async function cancelDownload(jobId: string): Promise<void> {
  cancelledJobs.add(jobId);
  if (hasNativeDownloader()) {
    await nativeCancel(jobId).catch(() => {});
  }
}

/** 用户主动取消（App 层据此不弹「下载失败」） */
export class DownloadCancelledError extends Error {
  constructor() {
    super('已取消下载');
    this.name = 'DownloadCancelledError';
  }
}

/** 从 URL 下载 GGUF，带进度回调（0~1） */
export async function downloadModel(
  url: string,
  onProgress: (progress: number, received: number, total: number) => void,
  expectedBytes?: number,
  jobId?: string,
): Promise<ModelRecord> {
  await ensureModelsDir();
  const fileName = url.split('/').pop() || `model-${Date.now()}.gguf`;
  const dest = `${MODELS_DIR}/${fileName}`;

  if (await RNFS.exists(dest)) {
    throw new Error('同名模型文件已存在，先删旧的或换个名字');
  }

  const id = jobId ?? `dl-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
  cancelledJobs.delete(id); // 复用同名 jobId 时清掉上次的取消标记

  // —— 原生流式下载（首选）：NSURLSession 直接落盘，进度主动轮询，支持取消 ——
  if (hasNativeDownloader()) {
    await nativeStart(url, dest, id);
    // 用户可能在 startDownload 之前就点了取消（探测阶段），这里补一道
    if (cancelledJobs.has(id)) {
      await nativeCancel(id).catch(() => {});
      throw new DownloadCancelledError();
    }
    try {
      await new Promise<void>((resolve, reject) => {
        const timer = setInterval(() => {
          // JS 侧取消标记优先：原生 cancel 早于 job 注册时靠它收尾
          if (cancelledJobs.has(id)) {
            clearInterval(timer);
            reject(new DownloadCancelledError());
            return;
          }
          nativeProgress(id)
            .then(st => {
              const frac = st.total > 0 ? Math.min(1, st.received / st.total) : 0;
              onProgress(frac, st.received, st.total || (expectedBytes ?? 0));
              if (st.state === 'done') {
                clearInterval(timer);
                resolve();
              } else if (st.state === 'cancelled') {
                clearInterval(timer);
                reject(new DownloadCancelledError());
              } else if (st.state === 'error') {
                clearInterval(timer);
                reject(new Error(st.error || '原生下载失败'));
              }
            })
            .catch(e => {
              clearInterval(timer);
              reject(e);
            });
        }, 400); // 400ms 轮询，原生 delegate 那边是实打实的字节数，不会 0
      });
    } catch (e) {
      // 取消/失败：清掉可能残留的半截文件，别留在模型目录变孤儿
      if (await RNFS.exists(dest)) {
        await RNFS.unlink(dest).catch(() => {});
      }
      throw e;
    }
    cancelledJobs.delete(id);
    const stat = await RNFS.stat(dest);
    const got = Number(stat.size);
    // 最后一道防线：原生误报 done 时绝不能把空包/半截包注册成模型。
    // 阈值：至少 1MB，且不少于标称的 90%（下载应精确等于 Content-Length）。
    const minOk = Math.max(1024 * 1024, (expectedBytes ?? 0) * 0.9);
    if (!got || got < minOk) {
      await RNFS.unlink(dest).catch(() => {});
      const gotMB = (got / 1024 / 1024).toFixed(2);
      const expMB = ((expectedBytes ?? 0) / 1024 / 1024).toFixed(2);
      throw new Error(
        `下载文件异常：实际 ${gotMB} MB / 预期 ${expMB} MB，未注册。请检查网络或代理后重试`,
      );
    }
    const record: ModelRecord = {
      id: fileName,
      url,
      file: dest,
      sizeBytes: got,
      addedAt: Date.now(),
    };
    await registerModel(record); // 串行注册，并发下载不互相覆盖
    return record;
  }

  // —— 回退：fetch Range 分块（原生模块没编进包时用）——
  let total = 0;
  try {
    const head = await fetch(url, {method: 'HEAD'});
    const len = head.headers.get('content-length');
    if (len) total = Number(len);
  } catch {
    // 探不到就用预设标称，再探不到进度条按已收 MB 显示
  }
  if (!total && expectedBytes && expectedBytes > 0) total = expectedBytes;

  const CHUNK = 1024 * 1024; // 1MB/块：buf + base64 + RN 桥拷贝峰值减半，RTT 开销可忽略
  let received = 0;
  for (;;) {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 60000);
    let res: Response;
    try {
      res = await fetch(url, {
        headers: {Range: `bytes=${received}-${received + CHUNK - 1}`},
        signal: ctl.signal,
      });
    } finally {
      clearTimeout(timer);
    }
    if (res.status === 200) {
      // 服务器无视 Range 整个甩过来：一次 arrayBuffer 会把整个 GGUF 塞进 JS 堆直接撑爆内存。
      // 超过 64MB、或连大小都拿不到（无法判定安全）一律拒掉，别为了一个下载把手机干崩。
      const len = Number(res.headers.get('content-length') || 0);
      if (len > 64 * 1024 * 1024 || total > 64 * 1024 * 1024 || (!len && !total)) {
        throw new Error('下载源不支持断点续传（Range），模型过大无法安全下载，请换支持 206 的源');
      }
      const buf = new Uint8Array(await res.arrayBuffer());
      await RNFS.writeFile(dest, u8ToB64(buf), 'base64');
      received = buf.byteLength;
      onProgress(total > 0 ? Math.min(1, received / total) : 0, received, total);
      break;
    }
    if (res.status !== 206) {
      throw new Error(`下载失败：HTTP ${res.status}`);
    }
    const buf = new Uint8Array(await res.arrayBuffer());
    if (buf.byteLength === 0) break;
    await RNFS.appendFile(dest, u8ToB64(buf), 'base64');
    received += buf.byteLength;
    // content-range 补真实总量（HEAD 被镜像吞 content-length 时的第二来源）
    const cr = res.headers.get('content-range');
    if (cr) {
      const t = Number(cr.split('/')[1]);
      if (t > 0) total = t;
    }
    onProgress(total > 0 ? Math.min(1, received / total) : 0, received, total);
    if (total > 0 && received >= total) break;
  }

  const stat = await RNFS.stat(dest);
  const record: ModelRecord = {
    id: fileName,
    url,
    file: dest,
    sizeBytes: Number(stat.size),
    addedAt: Date.now(),
  };
  await registerModel(record); // 串行注册（回退路径同样防并发覆盖）
  return record;
}

/** Uint8Array → base64（RN 不带 btoa，自己撸；按 0x8000 分段防栈溢出） */
function u8ToB64(bytes: Uint8Array): string {
  const table = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  let out = '';
  const len = bytes.length;
  for (let i = 0; i < len; i += 3) {
    const b0 = bytes[i];
    const b1 = i + 1 < len ? bytes[i + 1] : 0;
    const b2 = i + 2 < len ? bytes[i + 2] : 0;
    out += table[b0 >> 2] + table[((b0 & 3) << 4) | (b1 >> 4)];
    out += i + 1 < len ? table[((b1 & 15) << 2) | (b2 >> 6)] : '=';
    out += i + 2 < len ? table[b2 & 63] : '=';
  }
  return out;
}

/** 删除已下载的模型（文件 + 注册表记录），与加载/卸载/注册共用同一串行队列 */
export function deleteModel(id: string): Promise<void> {
  return runOp(async () => {
    // 正在用这个模型就先卸干净：否则 loaded 还指向已删文件的 context，
    // 用户重新下载同名模型点加载时会被 loaded?.id === id 短路复用旧 context。
    // 直接调 releaseLoaded() 而非 unloadModel()，后者会再入 runOp 造成自己等自己死锁。
    if (loaded?.id === id || loadingId === id) {
      await releaseLoaded();
    }
    const models = await listModels();
    const target = models.find((m) => m.id === id);
    if (target && (await RNFS.exists(target.file))) {
      await RNFS.unlink(target.file);
    }
    if ((await AsyncStorage.getItem(LAST_LOADED_KEY)) === id) {
      await AsyncStorage.removeItem(LAST_LOADED_KEY).catch(() => {});
    }
    await saveRegistry(models.filter((m) => m.id !== id));
  });
}

/**
 * 扫描模型目录，把"文件在但注册表没记录"的孤儿 GGUF 重新登记。
 * 场景：并行下载时注册表被互相覆盖，文件还在列表却空了——扫描即找回，不用重新下载。
 */
export async function rescanModels(): Promise<number> {
  await ensureModelsDir();
  const files = await RNFS.readDir(MODELS_DIR);
  const models = await listModels();
  const known = new Set(models.map((m) => m.file));
  let added = 0;
  for (const f of files) {
    if (!f.isFile() || !f.name.toLowerCase().endsWith('.gguf')) {
      continue;
    }
    const path = `${MODELS_DIR}/${f.name}`;
    if (known.has(path)) {
      continue;
    }
    models.push({
      id: f.name,
      url: '', // 孤儿恢复：来源 URL 已不可考，不影响使用
      file: path,
      sizeBytes: Number(f.size),
      addedAt: f.mtime ? new Date(f.mtime).getTime() : Date.now(),
    });
    added++;
  }
  if (added > 0) {
    await saveRegistry(models);
  }
  return added;
}

// ---------- 运行时：同一时间只加载一个模型（小内存机友好） ----------

let loaded: LoadedModel | null = null;
let loadingId: string | null = null;
let activeGen: GenerateHandle | null = null; // 正在跑的推理，卸载/切换前必须先停，否则 native use-after-free
let abortHook: (() => void) | null = null; // 通知聊天页中止整个 agent 循环（不只是当前一步）
let opQueue: Promise<unknown> = Promise.resolve(); // 串行锁：加载/卸载一个一个来，杜绝并发两份权重
let pendingOps = 0;

export function getLoaded(): LoadedModel | null {
  return loaded;
}

export function isLoading(): boolean {
  return loadingId !== null || pendingOps > 0;
}

/** 当前加载的模型是否启用了多模态（由同目录 mmproj 决定） */
export function isVisionEnabled(): boolean {
  return loaded?.vision === true;
}

/** 聊天页注册中止回调：从模型页切/卸模型时，先让 agent 循环收手 */
export function setAbortGenerationHook(fn: (() => void) | null): void {
  abortHook = fn;
}

/** 把加载/卸载塞进串行队列，前一个失败也不卡住后一个 */
function runOp<T>(fn: () => Promise<T>): Promise<T> {
  pendingOps++;
  const task = opQueue.then(fn, fn);
  opQueue = task.then(
    () => undefined,
    () => undefined,
  );
  return task.finally(() => {
    pendingOps--;
  });
}

/** 停掉正在跑的生成并等 native 收尾；必须在 release() 之前调 */
async function stopActiveGeneration(): Promise<void> {
  // 先通知聊天页收手：agent 循环可能正卡在工具执行/确认弹窗，此时 activeGen 为空，
  // 但照样得中止，否则切/卸模型后下一轮 generate() 会报错或串到刚加载的新模型上。
  try {
    abortHook?.();
  } catch {
    // 通知失败不阻塞
  }
  const h = activeGen;
  if (!h) return;
  activeGen = null;
  try {
    await h.stop();
  } catch {
    // 停止失败不阻塞
  }
}

/** 释放当前 context，并给 native 一点回收窗口，避免紧接着 initLlama 出现双份内存峰值 */
async function releaseLoaded(): Promise<void> {
  // 首次加载前没有可释放的东西，直接返回，别误触发中止钩子
  if (!loaded && !activeGen) return;
  await stopActiveGeneration();
  if (loaded) {
    const releasing = loaded.id;
    try {
      await loaded.context.release();
      logInfo('model_release', `${releasing} ok`);
    } catch (e) {
      logWarn('model_release', `${releasing} release failed: ${e instanceof Error ? e.message : String(e)}`);
    }
    loaded = null;
    // 主动卸载/切换/删除后不再计入「上次加载」；切换时 loadModel 成功后会写回新 id
    await AsyncStorage.removeItem(LAST_LOADED_KEY).catch(() => {});
    await new Promise<void>(r => setTimeout(r, 120));
  }
}

/** 加载模型（会先卸载当前已加载的）；参数按机型档位传入 */
export function loadModel(
  id: string,
  opts?: {nCtx?: number; threads?: number},
): Promise<LoadedModel> {
  return runOp(async () => {
    const models = await listModels();
    const target = models.find((m) => m.id === id);
    if (!target) throw new Error('注册表里没有这个模型');

    if (loaded?.id === id) return loaded; // 已加载，直接复用
    await releaseLoaded();

    loadingId = id;
    const t0 = Date.now();
    // 4GB 机单 App 内存上限约 2-2.5GB：标准档 3072，>1.4GB 模型再压到 2048 保住成功率
    // 这条保命线只限 iOS；Android 按物理内存档位（≥7GB 重炮档 8192）走，不跟着挨刀
    let nCtx = opts?.nCtx ?? 2048;
    if (Platform.OS === 'ios' && nCtx > 2048 && target.sizeBytes > 1.4 * 1024 ** 3) {
      nCtx = 2048;
    }
    // 4096 试验档（仅 iOS 默认关，另一版行为一字不动）：≤1.55GiB 放开，扛不住自动退回 2048；
    // Android 大内存机直接按 device.ts 档位跑，不套这条 iOS 专属上限。
    // 把「是否试验档」算成布尔，下面的失败回退只认它，绝不误伤非试验档的 4096（Android 6GB / iOS ≥5.5GiB）
    const ctx4096On =
      Platform.OS === 'ios' &&
      (await isCtx4096Enabled()) &&
      target.sizeBytes <= CTX4096_MAX_BYTES &&
      !(await isCtx4096Failed(id));
    if (ctx4096On) {
      nCtx = 4096;
    }
    try {
      // 同目录有 mmproj 就自动挂视觉：别的机型/自行换 VLM 的用户不用加额外设置，
      // 纯文本模型没 mmproj 时这段为零开销
      const dir = target.file.replace(/\/[^/]+$/, '');
      const mmprojFile = await RNFS.readDir(dir)
        .then(files => files.find(f => /mmproj/i.test(f.name) && /\.gguf$/i.test(f.name)))
        .catch(() => undefined);
      const baseParams = {
        model: target.file,
        n_ctx: nCtx,
        n_batch: 256,
        // llama.rn 不传 n_parallel 时原生默认 8 个并行槽（n_seq_max=8），
        // KV cache / batch / graph 预留全按 8 份配；App 是单模型串行推理，
        // 1 个槽就够，直接把这块常驻内存砍到 1/8，保住 4GB 机不触 jetsam。
        n_parallel: 1,
        n_threads: opts?.threads ?? 2,
        // 多模态需要关掉上下文滑动，否则媒体 token 位置会错
        ...(mmprojFile ? {ctx_shift: false} : {}),
      };
      // 2026-12-22：KV q8_0 + Flash Attention 再省一半 KV，给 4GB 机 2B 模型留余量；
      // cache_type_* 在 llama.cpp 仍标 Experimental，部分架构/视觉 mmproj 可能加载失败，
      // 失败就退回上面已验证的默认参数（n_parallel=1 不动），不连累模型加载。
      let kvMode = 'q8_0+fa(req)'; // 仅表示请求了这两项，native 可能静默回退
      let context: LlamaContext;
      try {
        context = await initLlama({
          ...baseParams,
          cache_type_k: 'q8_0',
          cache_type_v: 'q8_0',
          flash_attn_type: 'auto',
        });
      } catch (e) {
        // 4096 试验档扛不住：记一笔失败标记，直接退回已验证的 2048 默认 KV 只重试一次。
        // 不做「2048 q8_0/FA」中间档，避免 4GB 机连续三次加载 1.5GB 权重顶爆内存
        if (ctx4096On && nCtx === 4096) {
          await markCtx4096Failed(id);
          kvMode = 'default·fallback2048';
          await new Promise<void>(r => setTimeout(r, 120));
          context = await initLlama({...baseParams, n_ctx: 2048});
          nCtx = 2048;
          logWarn('model_load', `${id} 4096 加载失败，已自动退回 2048（${e instanceof Error ? e.message : String(e)}）`);
        } else {
          logWarn('model_load', `${id} q8_0/flash_attn 初始化失败，回退默认 KV: ${e instanceof Error ? e.message : String(e)}`);
          kvMode = 'default';
          // 第一次 initLlama 可能已在 native 分配了 KV，给回收窗口再重试，避免 4GB 机双份峰值
          await new Promise<void>(r => setTimeout(r, 120));
          context = await initLlama(baseParams);
        }
      }
      let vision = false;
      if (mmprojFile) {
        try {
          vision = await context.initMultimodal({
            path: mmprojFile.path,
            use_gpu: true,
            image_max_tokens: 256, // 256 视觉 token 够识别界面/物体，又不会把 4GB 机 KV 顶爆
          });
          logInfo('model_mmproj', `${id} mmproj=${mmprojFile.name} enabled=${vision}`);
        } catch (e) {
          logWarn('model_mmproj', `${id} init failed: ${e instanceof Error ? e.message : String(e)}`);
        }
      }
      loaded = { id, context, nCtx, vision };
      AsyncStorage.setItem(LAST_LOADED_KEY, id).catch(() => {});
      logInfo('model_load', `${id} size=${target.sizeBytes} nCtx=${nCtx} n_parallel=1 kv=${kvMode} vision=${vision} cost=${Date.now() - t0}ms`);
      return loaded;
    } catch (e) {
      logError('model_load', e, `${id} size=${target.sizeBytes} nCtx=${nCtx} cost=${Date.now() - t0}ms`);
      throw e;
    } finally {
      loadingId = null;
    }
  });
}

/** 卸载当前模型，释放内存 */
export function unloadModel(): Promise<void> {
  return runOp(releaseLoaded);
}

/**
 * 启动时自动恢复上次加载的模型。
 * iOS 切后台久了会直接 jetsam 掉进程，native context 不跨进程存活，回来就是未加载态；
 * 用户没主动卸载的话，按这个 key 静默装回去，体感就是「模型没掉」。
 * 用户已手动加载 / 主动卸载 / 文件已删 / 加载失败都不打扰，且失败只试一次，
 * 免得刚启动就反复 initLlama 把 App 又拖进崩溃循环。
 */
export async function restoreLastModel(
  opts?: {nCtx?: number; threads?: number},
): Promise<void> {
  if (loaded || loadingId) return; // 用户已经手动加载了，别把人家选的换掉
  const id = await AsyncStorage.getItem(LAST_LOADED_KEY).catch(() => null);
  if (!id) return;
  const models = await listModels().catch(() => []);
  if (!models.some((m) => m.id === id)) {
    await AsyncStorage.removeItem(LAST_LOADED_KEY).catch(() => {});
    return;
  }
  // 读 key / 列模型这几十毫秒里用户可能主动卸载或切了别的模型，装之前重查一次
  const latest = await AsyncStorage.getItem(LAST_LOADED_KEY).catch(() => null);
  if (latest !== id || loaded || loadingId) return;
  try {
    await loadModel(id, opts);
    logInfo('model_restore', `${id} ok`);
  } catch (e) {
    await AsyncStorage.removeItem(LAST_LOADED_KEY).catch(() => {});
    logWarn('model_restore', `${id} failed: ${e instanceof Error ? e.message : String(e)}`);
  }
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface GenerateHandle {
  finished: Promise<void>; // 流式生成结束（含被 stop 提前结束）
  stop: () => Promise<void>;
}

/**
 * 粗估 token 数（不做真 tokenize，够水位线用）：
 * 中文按 1 字 ≈ 1.1 token，其他按 4 字符 ≈ 1 token
 */
export function estimateTokens(text: string): number {
  const cjk = (text.match(/[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]/g) || []).length;
  const other = text.length - cjk;
  return Math.ceil(cjk * 1.1 + other / 4);
}

/**
 * 安全中断 native 生成。
 * llama.rn 的 d.ts 声明 stopCompletion(): Promise<void>，但 JSI 实现
 * （RNLlamaJSI.cpp）实际 `return jsi::Value::undefined()`——返回的是 undefined，
 * 不是 Promise。直接 `.catch()` 会抛 "Cannot read property 'catch' of undefined"，
 * 在流式 token 回调里触发就是整个 JS 崩溃。这里统一兜住两种返回。
 */
function safeStopCompletion(ctx: {stopCompletion: () => unknown}): void {
  try {
    const r = ctx.stopCompletion();
    if (r && typeof (r as Promise<void>).catch === 'function') {
      (r as Promise<void>).catch(() => {});
    }
  } catch {
    // native 已结束/重复 stop 时可能抛，忽略——中断是 best-effort
  }
}

/** 用本地模型流式生成回复；shouldStop 可在流式阶段主动刹车（如检测复读死循环） */
export async function generate(
  messages: ChatMessage[],
  onToken: (token: string) => void,
  opts?: {shouldStop?: (soFar: string) => boolean; media?: MediaBlock[]},
): Promise<GenerateHandle> {
  if (loadingId || pendingOps > 0) throw new Error('模型正在加载/卸载，请稍等');
  if (!loaded) throw new Error('没有已加载的模型');
  const ctx = loaded.context;
  const promptChars = messages.reduce((n, m) => n + m.content.length, 0);
  const media = loaded.vision ? opts?.media : undefined;
  // 生成上限不能超实际剩余上下文：App 层只留 30% nCtx 给生成，
  // 固定 2048 在 2048/1024 档位根本拿不到，还白扛 Metal 缓冲增长与卡退风险。
  // 留 32 token 余量；余量不足时按实际余量给，绝不硬塞超上下文。
  // 图片/视频块同样吃 KV（initMultimodal 的 image_max_tokens=256），按最坏 256/份扣，
  // 不然 70% 文本历史 + 图片后，n_predict 会把剩余上下文吃穿。
  const mediaTokens = (media?.length ?? 0) * 256;
  const promptTokens = estimateTokens(messages.map(m => m.content).join('\n')) + mediaTokens;
  const room = loaded.nCtx - promptTokens - 32;
  const nPredict = Math.min(2048, Math.max(0, room));
  logInfo('gen_start', `model=${loaded.id} nCtx=${loaded.nCtx} msgs=${messages.length} promptChars=${promptChars} media=${media?.length ?? 0} n_predict=${nPredict}`);

  // 仅在最后一条 user 消息上挂结构化媒体块；历史消息仍保持纯文本，不污染上下文
  const completionMessages = media?.length
    ? messages.map((m, i) =>
        i === messages.length - 1 && m.role === 'user'
          ? {...m, content: [{type: 'text', text: m.content}, ...media]}
          : m,
      )
    : messages;

  let stoppedByUs = false;
  let emitted = '';
  let lastStopCheck = 0;
  const task = ctx.completion(
    {
      messages: completionMessages,
      // 单次最多生成 token：原来 1024 约 900 中文字，正常一轮够用；
      // 2048 在 4GB 机上让生成期 Metal 缓冲一路涨，agent 背书时更是直接把手机撑卡退。
      // 2026-12-22 按用户要求放宽到 2048：让小脑瓜把 <think> 逼完再吐正文，不中途刹车；
      // 长链路内存风险仍在，靠手动「停止」和 n_ctx 水位兜底。
      // 2026-12-22 老周 P1-2：按实际剩余上下文动态封顶（见上方 nPredict），
      // 2048 只是上限不是硬给，避免 2048/1024 档虚报预算、白扛缓冲增长。
      n_predict: nPredict,
      temperature: 0.7,
      top_p: 0.9,
    },
    (data: { token?: string }) => {
      if (data.token) {
        onToken(data.token);
        emitted += data.token; // 纯聊天模式也要累计，否则 gen_end/gen_native 的 outChars 恒为 0
        // 后台刹车：只命中一次，不把主动中断当 native 异常打 ⚠️
        // 每 32 字判一次即可，别每 token 对整段跑正则/n-gram（长文本下 O(n²) 拖垮流式）
        if (opts?.shouldStop && !stoppedByUs) {
          if (emitted.length - lastStopCheck >= 32) {
            lastStopCheck = emitted.length;
            if (opts.shouldStop(emitted)) {
              stoppedByUs = true;
              safeStopCompletion(ctx);
            }
          }
        }
      }
    },
  );

  // 主动 stop / 切卸模型导致的 native 中断算正常收尾；其它异常必须抛给聊天页，
  // 否则模型崩了界面静默留半截气泡，用户以为网络卡了。
  const finished: Promise<void> = task.then(
    () => {
      logInfo('gen_end', `model=${loaded?.id ?? '?'} outChars=${emitted.length}`);
    },
    (err) => {
      if (stoppedByUs) return;
      logError('gen_native', err, `model=${loaded?.id ?? '?'} outChars=${emitted.length}`);
      throw err;
    },
  );

  const handle: GenerateHandle = {
    finished,
    stop: async () => {
      stoppedByUs = true;
      safeStopCompletion(ctx);
      await finished.catch(() => {}); // stop 不抛；真异常由 await handle.finished 接住
    },
  };
  activeGen = handle;
  const clearActive = () => {
    if (activeGen === handle) activeGen = null;
  };
  finished.then(clearActive, clearActive);
  return handle;
}
