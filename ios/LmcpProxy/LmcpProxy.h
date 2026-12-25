//
//  LmcpProxy.h
//  lmcp
//
//  原生流式下载 + HTTP 代理（JS 层只发起 + 轮询进度，不碰 base64 / RNFS 事件）
//

#import <Foundation/Foundation.h>
#import <React/RCTBridgeModule.h>

@interface LmcpProxy : NSObject <RCTBridgeModule, NSURLSessionDownloadDelegate>

// 通用 HTTP 请求（MCP 走代理用）；proxy 传 nil 表示直连
- (void)httpRequest:(NSString *)url
             method:(NSString *)method
            headers:(NSDictionary *)headers
               body:(NSString *)body
              proxy:(NSDictionary *)proxy
           resolver:(RCTPromiseResolveBlock)resolve
           rejecter:(RCTPromiseRejectBlock)reject;

// 用系统 Quick Look 全屏打开聊天附件：图片可捏合放大、视频直接播、文档可预览/分享
- (void)openFile:(NSString *)path
           title:(NSString *)title
        resolver:(RCTPromiseResolveBlock)resolve
        rejecter:(RCTPromiseRejectBlock)reject;

// ImageIO 降采样缩略图：聊天列表不解码原图，护住 4GB 内存
- (void)makeThumbnail:(NSString *)path
               toPath:(NSString *)thumbPath
              maxSize:(NSInteger)maxSize
             resolver:(RCTPromiseResolveBlock)resolve
             rejecter:(RCTPromiseRejectBlock)reject;

@end
