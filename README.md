# lmcp

iPhone 本地 LLM 手机指挥台：模型、会话、MCP 工具全在本机跑，离线可用。

> ## 支持机型
>
> **本构建目前仅支持 iPhone 13（含 13 mini / 13 Pro / 13 Pro Max）。**
>
> 内存、上下文长度、线程数都是按 iPhone 13 的 4GB 内存实测调的档位。其他机型未经实测，
> 直接使用容易卡退（jetsam）。**其他型号想用，请自行编译并调整档位。**

## 能做什么

- 本地 GGUF 推理（llama.rn / llama.cpp），一次只加载一个模型，4GB 机自动压上下文
- MCP Streamable HTTP 串行连接、工具编号、自动重连、断开、HTTP 代理
- Agent 循环：模型自己调工具，`<think>` / `<tool>` 气泡默认折叠，点开才展开
- 会话落库、备份导入导出、上下文水位显示、后台下载
- 切后台自动收手保存已生成内容；进程被系统回收后，回前台静默恢复上次模型（仅 iPhone 13）
- 诊断日志：`我的 iPhone → lmcp → logs/lmcp.log`（不记正文、token、密钥）

## 自行编译（iOS）

```sh
git clone https://github.com/cfsend/lmcp.git
cd lmcp
npm install
cd ios && pod install && cd ..
npm run ios
```

也可以直接用 Xcode 打开 `ios/lmcp.xcodeproj`，选自己的真机，配好 Signing 后
`Product → Archive` 导出 IPA。环境要求见 [React Native 环境搭建](https://reactnative.dev/docs/set-up-your-environment)。

### 换机型要改什么

1. `src/device.ts` 的 `IPHONE13_IDS` 加入你的机型标识（`DeviceInfo.getDeviceId()` 的返回值，
   比如 `iPhone15,2`），否则启动不会自动恢复上次模型。
2. 同文件 `getDeviceTier()` 里按你的实际内存调 `maxModelBytes` / `nCtx` / `threads`。
   4GB 档的 `n_ctx=3072`（>1.4GB 模型压到 2048）和 `n_parallel=1` 是保住不卡退的关键，别轻易放大。
3. 重新编译安装。

## Android

`bridge/` 下是 Termux + proot-distro 的 MCP 桥接端（含 Termux:API 硬件工具白名单），
Android 端目前只作为桥接客户端，不提供预编译 APK。
