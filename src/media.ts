import {Alert, Linking, NativeModules, Platform} from 'react-native';
import RNFS from 'react-native-fs';
import {launchCamera, launchImageLibrary} from 'react-native-image-picker';
import {logWarn} from './log';
import {pickSingle, isCancel, releaseSecureAccess} from 'react-native-document-picker';

export type MediaKind = 'image' | 'video' | 'file';

export type MediaAttachment = {
  id: string;
  uri: string; // 稳定 file:// 路径（已复制到 App 文档目录，跨重启有效）
  name: string;
  kind: MediaKind;
  mime: string;
  size: number;
  thumbUri?: string; // iOS ImageIO 降采样小图：聊天气泡只解它，不解码原图
};

const MEDIA_DIR = `${RNFS.DocumentDirectoryPath}/media`;
const MAX_BYTES = 200 * 1024 * 1024; // 单文件 200MB 上限，别把 4GB 机器的磁盘和内存一起塞爆
const MAX_TEXT_BYTES = 64 * 1024; // 文本文件最多读 64KB 进 prompt，防把上下文顶穿

/**
 * 按当前生效 nCtx 算文本附件进 prompt 的字符上限（老周 P1-1）：
 * App 只留 30% nCtx 给生成，最坏按中文 1.1 token/字估，取 12% nCtx 字符，
 * 保证最后一条 user 里的附件正文不会把上下文顶穿；128 字下限防极短档位啥都读不了。
 * 这是整条消息所有文本附件的总字符预算，不是单份文件的额度。
 */
export function attachmentTextLimit(nCtx: number): number {
  return Math.min(MAX_TEXT_BYTES, Math.max(128, Math.floor(nCtx * 0.12)));
}
const TEXT_EXTS = /\.(txt|md|json|csv|log|py|js|ts|tsx|jsx|html|css|yml|yaml|xml|sh|sql|ini|conf)$/i;

function kindOf(name: string, mime: string): MediaKind {
  if (/^image\//i.test(mime) || /\.(png|jpe?g|gif|webp|bmp|heic)$/i.test(name)) return 'image';
  if (/^video\//i.test(mime) || /\.(mp4|mov|m4v|avi|mkv)$/i.test(name)) return 'video';
  return 'file';
}

function safeName(name: string): string {
  return name.replace(/[^a-zA-Z0-9._-]/g, '_').slice(-80) || 'attachment';
}

function fmtSize(n: number): string {
  if (n < 1024) return `${n}B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)}KB`;
  return `${(n / 1024 / 1024).toFixed(1)}MB`;
}

/** iOS ImageIO 降采样 240px 缩略图，失败不挡发送（气泡会退回图标块） */
async function buildThumbnail(dest: string, kind: MediaKind): Promise<string | undefined> {
  if (kind !== 'image' || Platform.OS !== 'ios') return undefined;
  const native = NativeModules.LmcpProxy as
    | {makeThumbnail?: (p: string, out: string, max: number) => Promise<string>}
    | undefined;
  if (!native?.makeThumbnail) return undefined;
  const thumb = `${dest.replace(/\.[^.]+$/, '')}.thumb.jpg`;
  try {
    await native.makeThumbnail(dest, thumb, 240);
    return `file://${thumb}`;
  } catch {
    return undefined;
  }
}

/** 把选择器返回的临时 uri 复制到 App 自己的 media 目录，拿到稳定路径 */
async function persistPicked(
  srcUri: string,
  name: string,
  mime: string,
): Promise<MediaAttachment> {
  const src = srcUri.replace(/^file:\/\//, '');
  const exists = await RNFS.exists(src);
  if (!exists) throw new Error('读不到选中的文件，可能已被系统清理');
  const st = await RNFS.stat(src);
  const size = Number(st.size) || 0;
  if (size > MAX_BYTES) {
    throw new Error(`文件太大（${fmtSize(size)}），上限 ${fmtSize(MAX_BYTES)}`);
  }
  await RNFS.mkdir(MEDIA_DIR);
  const dest = `${MEDIA_DIR}/${Date.now()}-${Math.random().toString(36).slice(2, 6)}-${safeName(name)}`;
  await RNFS.copyFile(src, dest);
  const kind = kindOf(name, mime);
  const thumbUri = await buildThumbnail(dest, kind);
  return {
    id: `att-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    uri: `file://${dest}`,
    name,
    kind,
    mime,
    size,
    thumbUri,
  };
}

/** 拍照：只取照片，不塞 base64 进 JS 内存 */
export async function pickCamera(): Promise<MediaAttachment | null> {
  const res = await launchCamera({
    mediaType: 'photo',
    quality: 0.8,
    includeBase64: false,
    saveToPhotos: false,
  });
  if (res.didCancel) return null;
  if (res.errorCode) throw new Error(res.errorMessage || `拍照失败：${res.errorCode}`);
  const asset = res.assets?.[0];
  if (!asset?.uri) return null;
  return persistPicked(asset.uri, asset.fileName || `photo-${Date.now()}.jpg`, asset.type || 'image/jpeg');
}

/** 图库：图片 + 视频，单选 */
export async function pickLibrary(): Promise<MediaAttachment | null> {
  const res = await launchImageLibrary({
    mediaType: 'mixed',
    selectionLimit: 1,
    includeBase64: false,
  });
  if (res.didCancel) return null;
  if (res.errorCode) throw new Error(res.errorMessage || `读取图库失败：${res.errorCode}`);
  const asset = res.assets?.[0];
  if (!asset?.uri) return null;
  return persistPicked(
    asset.uri,
    asset.fileName || `media-${Date.now()}.jpg`,
    asset.type || 'image/jpeg',
  );
}

/** 文件：任意文档，复制后释放 security-scoped 访问 */
export async function pickFile(): Promise<MediaAttachment | null> {
  let res;
  try {
    res = await pickSingle({});
  } catch (e) {
    if (isCancel(e)) return null;
    throw e;
  }
  if (!res?.uri) return null;
  try {
    return await persistPicked(res.uri, res.name || `file-${Date.now()}`, res.type || 'application/octet-stream');
  } finally {
    releaseSecureAccess([res.uri]).catch(() => {});
  }
}

/** 给 llama.rn 0.13 结构化 content 用的媒体块（图片 image_url / 视频 video_url） */
export function mediaParts(attachments: MediaAttachment[]): Array<
  | {type: 'image_url'; image_url: {url: string}}
  | {type: 'video_url'; video_url: {url: string}}
> {
  return attachments
    .filter(a => a.kind === 'image' || a.kind === 'video')
    .map(a =>
      a.kind === 'image'
        ? {type: 'image_url' as const, image_url: {url: a.uri}}
        : {type: 'video_url' as const, video_url: {url: a.uri}},
    );
}

/**
 * 附件的文字说明：纯文本模型至少知道用户传了什么；
 * 文本文件直接把内容读出来（≤64KB），让不看图的模型也能「读懂」文档。
 */
export async function buildAttachmentNote(
  attachments: MediaAttachment[],
  maxTextChars = attachmentTextLimit(2048),
): Promise<string> {
  if (attachments.length === 0) return '';
  const lines = [`[随消息附带 ${attachments.length} 个文件]`];
  for (const a of attachments) {
    const label = a.kind === 'image' ? '图片' : a.kind === 'video' ? '视频' : '文件';
    lines.push(`- ${label}：${a.name}（${fmtSize(a.size)}）`);
  }
  lines.push('（若当前模型支持视觉，图片/视频已同时作为多模态输入；否则只能看到这份说明）');
  const textParts: string[] = [];
  let remain = maxTextChars;
  for (const a of attachments) {
    if (remain <= 0) break; // 总额花完即停，文件清单已在上方列出，点开附件仍可看全文
    if (!TEXT_EXTS.test(a.name) || a.size > MAX_TEXT_BYTES) continue;
    // 老周 P1-1：最后一条 user 无条件保留，附件正文必须按当前 nCtx 预算截断，
    // 而且多份文本附件共享同一份预算（逐份扣减，含标题/结束标记与截断提示），
    // 不然 6KB ASCII / 1KB 中文或几份文件叠一起就能把 2048 档上下文顶穿。
    const frameChars = a.name.length + 20; // `--- name ---\n` + `\n--- 结束 ---`
    const truncHint = `\n（内容已截断，完整文件在附件「${a.name}」，点开查看）`;
    const limit = Math.min(remain - frameChars - truncHint.length, maxTextChars);
    if (limit <= 0) break;
    try {
      const body = await RNFS.readFile(a.uri.replace(/^file:\/\//, ''), 'utf8');
      const clipped = body.slice(0, limit);
      const trunc = body.length > limit ? truncHint : '';
      if (clipped.trim()) {
        const part = `--- ${a.name} ---\n${clipped}${trunc}\n--- 结束 ---`;
        textParts.push(part);
        remain -= part.length;
      }
    } catch {
      // 读不出来不阻塞发送
    }
  }
  if (textParts.length) lines.push('', ...textParts);
  return lines.join('\n');
}

/** 删除附件副本（用户手点 × 移除刚选的附件时用） */
export async function removeAttachmentFile(a: MediaAttachment): Promise<void> {
  try {
    await RNFS.unlink(a.uri.replace(/^file:\/\//, ''));
    if (a.thumbUri) await RNFS.unlink(a.thumbUri.replace(/^file:\/\//, ''));
  } catch {
    // 文件已不在就算了
  }
}

/**
 * 全屏打开已发送附件：
 * - iOS 走原生 Quick Look（图片捏合放大 / 视频直接播 / PDF·文本·文档可预览与分享）
 * - 其他平台退回系统 Linking，实在打不开给明确提示，不静默装死
 */
export async function openMediaAttachment(a: MediaAttachment): Promise<void> {
  const path = a.uri.replace(/^file:\/\//, '');
  if (!(await RNFS.exists(path))) {
    throw new Error('文件已不在，可能已被系统清理，重新发一次吧');
  }
  if (Platform.OS === 'ios') {
    const native = NativeModules.LmcpProxy as
      | {openFile?: (p: string, title: string) => Promise<unknown>}
      | undefined;
    if (native?.openFile) {
      await native.openFile(path, a.name);
      return;
    }
  }
  const can = await Linking.canOpenURL(a.uri);
  if (!can) throw new Error('系统找不到能打开这个文件的 App');
  await Linking.openURL(a.uri);
}

/**
 * 启动时清理超过 24 小时的媒体副本，防止 media 目录无限堆积。
 * keepUris 是历史会话仍在引用的附件：聊天里点得开的东西绝不能因为「过期」被偷偷删掉。
 */
export async function cleanupOldMedia(keepUris?: Set<string>): Promise<void> {
  if (!(await RNFS.exists(MEDIA_DIR))) return;
  const cutoff = Date.now() - 24 * 60 * 60 * 1000;
  const files = await RNFS.readDir(MEDIA_DIR).catch(() => []);
  for (const f of files) {
    if (f.isDirectory()) continue;
    if (keepUris?.has(`file://${f.path}`)) continue;
    const mtime = f.mtime ? new Date(f.mtime).getTime() : 0;
    if (mtime && mtime < cutoff) {
      await RNFS.unlink(f.path).catch(() => {});
    }
  }
}

/** 打开失败统一提示，别把异常吞成「点了没反应」 */
export function warnOpenFailure(a: MediaAttachment, e: unknown): void {
  const msg = e instanceof Error ? e.message : String(e);
  logWarn('media_open', `${a.name} ${msg}`);
  Alert.alert('打不开这个附件', msg);
}
