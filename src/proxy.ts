/**
 * HTTP 代理配置（Clash/Surge 的 http 端口，走 CONNECT 隧道转发 https）
 * 设置存 AsyncStorage，App 启动时同步给原生模块 LmcpProxy。
 * 只支持 http 代理（socks5 不做：少见 + 需要另写原生 socket 隧道）。
 */
import AsyncStorage from '@react-native-async-storage/async-storage';
import {NativeModules} from 'react-native';

export interface ProxyConfig {
  enabled: boolean;
  host: string; // 如 127.0.0.1
  port: number; // 如 7890
  user: string; // 可选
  pass: string; // 可选
}

const PROXY_KEY = 'lmcp.proxy.v1';
const DEFAULT: ProxyConfig = {enabled: false, host: '', port: 7890, user: '', pass: ''};

const Native = (NativeModules as Record<string, any>).LmcpProxy as
  | {
      configureProxy: (p: object | null) => void;
      startDownload: (url: string, dest: string, jobId: string) => Promise<boolean>;
      getProgress: (
        jobId: string,
      ) => Promise<{state: string; received: number; total: number; error: string}>;
      cancelDownload: (jobId: string) => Promise<boolean>;
      httpRequest: (
        url: string,
        method: string,
        headers: Record<string, string>,
        body: string,
        proxy: object | null,
      ) => Promise<{status: number; headers: Record<string, string>; text: string}>;
    }
  | undefined;

/** 原生下载模块是否可用（模块没编进包时回退到 fetch 分块） */
export function hasNativeDownloader(): boolean {
  return !!Native?.startDownload;
}

export async function getProxy(): Promise<ProxyConfig> {
  try {
    const raw = await AsyncStorage.getItem(PROXY_KEY);
    if (!raw) return DEFAULT;
    const p = JSON.parse(raw) as Partial<ProxyConfig>;
    return {
      enabled: !!p.enabled,
      host: typeof p.host === 'string' ? p.host : '',
      port: Number(p.port) > 0 ? Number(p.port) : 7890,
      user: typeof p.user === 'string' ? p.user : '',
      pass: typeof p.pass === 'string' ? p.pass : '',
    };
  } catch {
    return DEFAULT;
  }
}

/** 存配置 + 同步给原生（原生读 NSUserDefaults，进程内立即生效） */
export async function setProxy(cfg: ProxyConfig): Promise<void> {
  await AsyncStorage.setItem(PROXY_KEY, JSON.stringify(cfg));
  syncProxyToNative(cfg);
}

/** App 启动时调一次，把持久化的代理灌进原生 */
export async function syncProxyOnBoot(): Promise<void> {
  syncProxyToNative(await getProxy());
}

function syncProxyToNative(cfg: ProxyConfig): void {
  if (!Native?.configureProxy) return;
  Native.configureProxy(
    cfg.enabled && cfg.host.trim()
      ? {
          host: cfg.host.trim(),
          port: cfg.port,
          user: cfg.user,
          pass: cfg.pass,
        }
      : null,
  );
}

export interface NativeProgress {
  state: 'downloading' | 'done' | 'error' | 'cancelled' | 'unknown';
  received: number;
  total: number;
  error: string;
}

export function nativeStart(url: string, dest: string, jobId: string): Promise<boolean> {
  if (!Native) throw new Error('原生下载模块不可用');
  return Native.startDownload(url, dest, jobId);
}

export function nativeProgress(jobId: string): Promise<NativeProgress> {
  if (!Native) throw new Error('原生下载模块不可用');
  return Native.getProgress(jobId) as Promise<NativeProgress>;
}

export function nativeCancel(jobId: string): Promise<boolean> {
  if (!Native) throw new Error('原生下载模块不可用');
  return Native.cancelDownload(jobId);
}

/** 原生通用 HTTP 请求（MCP 走代理用）。无原生模块时抛错，调用方回退 JS fetch */
export function nativeHttpRequest(
  url: string,
  method: string,
  headers: Record<string, string>,
  body: string,
  proxy: ProxyConfig | null,
): Promise<{status: number; headers: Record<string, string>; text: string}> {
  if (!Native?.httpRequest) throw new Error('原生 HTTP 模块不可用');
  const p =
    proxy && proxy.enabled && proxy.host.trim()
      ? {
          host: proxy.host.trim(),
          port: proxy.port,
          user: proxy.user,
          pass: proxy.pass,
        }
      : null;
  return Native.httpRequest(url, method, headers, body, p);
}
