/**
 * 机型识别与档位适配（iOS / Android 通用）
 * 只看物理内存，不看型号名：iPhone 11/12/13 的 4GB 与 4GB Android 机同档，
 * 以后换什么机型都不用改档位表：
 *   ≥3GB 内存  : 轻量档 —— 最多 0.9GB 模型，上下文 1024，2 线程
 *   ≥3.5GB     : 标准档（4GB 机）—— 最多 2.0GB 模型，上下文 3072（>1.4GB 由 llm.ts 压到 2048），2 线程
 *   ≥5.5GB     : 进阶档（6GB 机）—— 最多 3.2GB 模型，上下文 4096，4 线程
 *   ≥7GB       : 重炮档（8GB+ 机）—— 最多 4.5GB 模型，上下文 8192，4 线程
 * GPU（iOS Metal / Android Vulkan）由 llama.cpp 自动卸载，不用手动配
 */
import DeviceInfo from 'react-native-device-info';

export interface DeviceTier {
  model: string; // 如 "iPhone 13"
  ramGB: number; // 物理内存（向上取整到常见档位）
  maxModelBytes: number; // 该档位允许的最大 GGUF 文件大小
  nCtx: number; // 推荐上下文长度
  threads: number; // 推荐线程数
  tierLabel: string;
}

let cached: DeviceTier | null = null;

// 本构建只按 iPhone 13 系列调过内存/上下文/线程档位，其他机型未经实测。
// 注意这里用内部机型标识（iPhone14,x），不是 getModel() 的展示名。
const IPHONE13_IDS = new Set([
  'iPhone14,4', // 13 mini
  'iPhone14,5', // 13
  'iPhone14,2', // 13 Pro
  'iPhone14,3', // 13 Pro Max
]);

/** 当前机型是否是本构建验证过的 iPhone 13 系列 */
export function isSupportedModel(): boolean {
  try {
    return IPHONE13_IDS.has(DeviceInfo.getDeviceId());
  } catch {
    return false; // 探测不到就按不支持处理，只影响自动恢复，手动加载不受限
  }
}

export async function getDeviceTier(): Promise<DeviceTier> {
  if (cached) {
    return cached;
  }

  const model = await DeviceInfo.getModel();
  const bytes = await DeviceInfo.getTotalMemory(); // 物理内存字节数
  const rawGB = bytes / 1024 ** 3;

  let tier: DeviceTier;
  if (rawGB >= 7) {
    tier = {
      model,
      ramGB: 8,
      maxModelBytes: 4.5 * 1024 ** 3,
      nCtx: 8192,
      threads: 4,
      tierLabel: '重炮档',
    };
  } else if (rawGB >= 5.5) {
    tier = {
      model,
      ramGB: 6,
      maxModelBytes: 3.2 * 1024 ** 3,
      nCtx: 4096,
      threads: 4,
      tierLabel: '进阶档',
    };
  } else if (rawGB >= 3.5) {
    tier = {
      model,
      ramGB: 4,
      // iOS 给 4GB 机的单 App 内存上限约 2-2.5GB，≤2GB 的模型关后台能跑（超 1.6GB 下载时会再确认）
      maxModelBytes: 2.0 * 1024 ** 3,
      // 4GB 机 KV cache 和权重叠加容易触 jetsam：档位 3072；>1.4GB 模型再压到 2048
      nCtx: 3072,
      threads: 2,
      tierLabel: '标准档',
    };
  } else {
    tier = {
      model,
      ramGB: Math.max(2, Math.round(rawGB)),
      maxModelBytes: 0.9 * 1024 ** 3,
      nCtx: 1024,
      threads: 2,
      tierLabel: '轻量档',
    };
  }

  cached = tier;
  return tier;
}
