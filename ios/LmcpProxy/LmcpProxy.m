//
//  LmcpProxy.m
//  lmcp
//
//  原生流式下载：NSURLSessionDownloadTask + HTTP 代理 + 主动轮询进度 + 取消。
//  JS 只负责「发起 / 轮询 / 取消」，不碰 base64、不依赖 RNFS 事件通道。
//

#import "LmcpProxy.h"
#import <CFNetwork/CFNetwork.h>
#import <ImageIO/ImageIO.h>
#import <QuickLook/QuickLook.h>
#import <UIKit/UIKit.h>

// Quick Look 数据源：按附件路径持有，直到用户关掉预览；避免临时对象被 ARC 回收导致空白页
@interface LmcpPreviewSource : NSObject <QLPreviewControllerDataSource>
@property (nonatomic, strong) NSURL *url;
@property (nonatomic, copy) NSString *title;
@end

@implementation LmcpPreviewSource
- (NSInteger)numberOfPreviewItemsInPreviewController:(QLPreviewController *)controller {
  return 1;
}
- (id<QLPreviewItem>)previewController:(QLPreviewController *)controller
                    previewItemAtIndex:(NSInteger)index {
  return self;
}
- (NSURL *)previewItemURL {
  return self.url;
}
- (NSString *)previewItemTitle {
  return self.title;
}
@end

static UIViewController *LmcpTopViewController(void) {
  UIViewController *vc = nil;
  for (UIScene *scene in UIApplication.sharedApplication.connectedScenes) {
    if (![scene isKindOfClass:[UIWindowScene class]]) continue;
    UIWindowScene *ws = (UIWindowScene *)scene;
    if (ws.activationState != UISceneActivationStateForegroundActive) continue;
    for (UIWindow *win in ws.windows) {
      if (win.isKeyWindow && win.rootViewController) {
        vc = win.rootViewController;
        break;
      }
    }
    if (!vc && ws.windows.firstObject.rootViewController) {
      vc = ws.windows.firstObject.rootViewController;
    }
    if (vc) break;
  }
  if (!vc) vc = UIApplication.sharedApplication.keyWindow.rootViewController;
  while (vc.presentedViewController) vc = vc.presentedViewController;
  return vc;
}

@interface LmcpProxy ()
@property (nonatomic, strong) NSMutableDictionary<NSString *, NSMutableDictionary *> *jobs;
@property (nonatomic, strong) NSLock *jobLock;
@property (nonatomic, strong) LmcpPreviewSource *previewSource;
@end

@implementation LmcpProxy

RCT_EXPORT_MODULE()

- (instancetype)init {
  if (self = [super init]) {
    _jobs = [NSMutableDictionary new];
    _jobLock = [NSLock new];
  }
  return self;
}

+ (BOOL)requiresMainQueueSetup {
  return NO;
}

// 代理配置：@{host, port, user, pass} 或 null（清掉）
RCT_EXPORT_METHOD(configureProxy:(NSDictionary *)proxy)
{
  NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
  if (proxy && [proxy isKindOfClass:[NSDictionary class]] && [proxy[@"host"] length]) {
    [ud setObject:proxy forKey:@"lmcp.proxy"];
  } else {
    [ud removeObjectForKey:@"lmcp.proxy"];
  }
}

// 通用 HTTP 请求（给 MCP 用）：代理配置由 JS 作为参数传入，不依赖 NSUserDefaults 时序。
// 有代理时走 default session + connectionProxyDictionary；无代理时普通 default session。
// MCP 是短请求，超时给 30/60 秒，不像下载那样挂 1 小时。
RCT_EXPORT_METHOD(httpRequest:(NSString *)url
                      method:(NSString *)method
                     headers:(NSDictionary *)headers
                        body:(NSString *)body
                       proxy:(NSDictionary *)proxy
                    resolver:(RCTPromiseResolveBlock)resolve
                    rejecter:(RCTPromiseRejectBlock)reject)
{
  NSURL *nsUrl = [NSURL URLWithString:url];
  if (!nsUrl) {
    reject(@"bad_url", @"URL 不合法", nil);
    return;
  }

  BOOL hasProxy = proxy && [proxy isKindOfClass:[NSDictionary class]] && [proxy[@"host"] length] > 0;
  NSURLSessionConfiguration *cfg = [NSURLSessionConfiguration defaultSessionConfiguration];
  if (hasProxy) {
    // 写进 NSUserDefaults 让已有的 didReceiveChallenge 回调复用代理账密认证
    [[NSUserDefaults standardUserDefaults] setObject:proxy forKey:@"lmcp.proxy"];
    cfg.connectionProxyDictionary = @{
      @"HTTPEnable":  @YES,
      @"HTTPProxy":   proxy[@"host"],
      @"HTTPPort":    proxy[@"port"] ?: @(7890),
      @"HTTPSEnable": @YES,
      @"HTTPSProxy":  proxy[@"host"],
      @"HTTPSPort":   proxy[@"port"] ?: @(7890),
    };
  }
  cfg.timeoutIntervalForRequest = 30;
  cfg.timeoutIntervalForResource = 60;

  NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:nsUrl];
  req.HTTPMethod = method.length ? method : @"POST";
  for (NSString *key in headers) {
    [req setValue:headers[key] forHTTPHeaderField:key];
  }
  if (body.length) {
    req.HTTPBody = [body dataUsingEncoding:NSUTF8StringEncoding];
  }

  NSURLSession *session = [NSURLSession sessionWithConfiguration:cfg delegate:self delegateQueue:nil];
  NSURLSessionDataTask *task = [session dataTaskWithRequest:req
                                         completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
    [session finishTasksAndInvalidate];
    if (error) {
      reject(@"http_error", error.localizedDescription, error);
      return;
    }
    NSHTTPURLResponse *http = (NSHTTPURLResponse *)response;
    NSMutableDictionary *respHeaders = [NSMutableDictionary dictionary];
    for (NSString *key in http.allHeaderFields) {
      respHeaders[[key lowercaseString]] = [NSString stringWithFormat:@"%@", http.allHeaderFields[key]];
    }
    NSString *text = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] ?: @"";
    resolve(@{@"status": @(http.statusCode), @"headers": respHeaders, @"text": text});
  }];
  [task resume];
}

// 发起下载：返回 jobId，进度靠 getProgress 轮询
RCT_EXPORT_METHOD(startDownload:(NSString *)url
                  destination:(NSString *)dest
                        jobId:(NSString *)jobId
                     resolver:(RCTPromiseResolveBlock)resolve
                     rejecter:(RCTPromiseRejectBlock)reject)
{
  NSURL *nsUrl = [NSURL URLWithString:url];
  if (!nsUrl) {
    reject(@"bad_url", @"URL 不合法", nil);
    return;
  }
  // 代理配置决定用哪种 session：
  // - 有代理：必须用 default session（iOS 的 background session 会忽略 connectionProxyDictionary，代理走不通）；
  //   后台被挂起断了就靠 resumeData 断点续传，下次重下从断点继续。
  // - 没代理：用 background session，系统接管下载，切后台/锁屏也能继续下完。
  NSDictionary *proxy = [[NSUserDefaults standardUserDefaults] objectForKey:@"lmcp.proxy"];
  BOOL hasProxy = proxy && [proxy[@"host"] length] > 0;

  NSURLSessionConfiguration *cfg;
  if (hasProxy) {
    cfg = [NSURLSessionConfiguration defaultSessionConfiguration];
    NSString *host = proxy[@"host"];
    NSNumber *port = proxy[@"port"] ?: @(7890);
    // 用字符串字面量做 key：kCFNetworkProxiesHTTPS* 常量在 iOS 上未暴露（macOS only），
    // 但这些 key 本身就是固定字符串，字面量写法 iOS/macOS 都通用，避免编译失败。
    cfg.connectionProxyDictionary = @{
      @"HTTPEnable":  @YES,
      @"HTTPProxy":   host,
      @"HTTPPort":    port,
      @"HTTPSEnable": @YES,
      @"HTTPSProxy":  host,
      @"HTTPSPort":   port,
    };
  } else {
    // 唯一 identifier：每个下载任务一个，避免和别的任务/历史 session 撞车
    NSString *bid = [@"lmcp.bg." stringByAppendingString:jobId];
    cfg = [NSURLSessionConfiguration backgroundSessionConfigurationWithIdentifier:bid];
  }
  // 放宽请求超时：切后台短暂挂起回来后连接不因空窗被判超时断掉；1 小时总超时兜底防永久挂死。
  cfg.timeoutIntervalForRequest = 3600;
  cfg.timeoutIntervalForResource = 3600;

  NSURLSession *session = [NSURLSession sessionWithConfiguration:cfg delegate:self delegateQueue:nil];
  NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:nsUrl];

  // 断点续传（仅 default/有代理路径）：resumeData 按目标文件存，重下时能续上。
  // background session 由系统自己管续传，不用这里的 resumeData。
  NSString *resumePath = hasProxy ? [dest stringByAppendingString:@".resume"] : nil;
  NSURLSessionDownloadTask *task = nil;
  NSData *resumeData = resumePath ? [NSData dataWithContentsOfFile:resumePath] : nil;
  if (resumeData.length) {
    @try {
      task = [session downloadTaskWithResumeData:resumeData];
    } @catch (NSException *e) {
      (void)e;
      task = nil; // resumeData 失效就从头下
    }
  }
  if (!task) task = [session downloadTaskWithRequest:req];
  task.taskDescription = jobId;

  NSMutableDictionary *job = [NSMutableDictionary dictionaryWithDictionary:@{
    @"state": @"downloading",
    @"received": @0,
    @"total": @0,
    @"task": task,
    @"session": session,
    @"dest": dest,
    @"resumePath": resumePath ?: @"",
  }];
  [self.jobLock lock];
  self.jobs[jobId] = job;
  [self.jobLock unlock];

  [task resume];
  resolve(@YES);
}

// 轮询进度：{state: downloading|done|error|cancelled, received, total, error}
RCT_EXPORT_METHOD(getProgress:(NSString *)jobId
                     resolver:(RCTPromiseResolveBlock)resolve
                     rejecter:(RCTPromiseRejectBlock)reject)
{
  [self.jobLock lock];
  NSDictionary *job = [self.jobs objectForKey:jobId];
  NSDictionary *res = job ? @{
    @"state": job[@"state"] ?: @"unknown",
    @"received": job[@"received"] ?: @0,
    @"total": job[@"total"] ?: @0,
    @"error": job[@"error"] ?: @"",
  } : @{
    @"state": @"unknown", @"received": @0, @"total": @0, @"error": @"",
  };
  [self.jobLock unlock];
  resolve(res);
}

// 取消下载：立刻断连、标记 cancelled（临时文件由系统回收）
RCT_EXPORT_METHOD(cancelDownload:(NSString *)jobId
                        resolver:(RCTPromiseResolveBlock)resolve
                        rejecter:(RCTPromiseRejectBlock)reject)
{
  [self.jobLock lock];
  NSMutableDictionary *job = [self.jobs objectForKey:jobId];
  if (job) {
    job[@"state"] = @"cancelled";
    NSURLSessionDownloadTask *task = job[@"task"];
    NSString *resumePath = job[@"resumePath"];
    if (task) {
      if (resumePath.length) {
        // 走代理的 default session：取消时攒下 resumeData，下次重下从断点继续
        [task cancelByProducingResumeData:^(NSData * _Nullable resumeData) {
          if (resumeData.length) {
            [resumeData writeToFile:resumePath atomically:YES];
          }
        }];
      } else {
        [task cancel]; // background session 由系统管，直接取消
      }
    }
  }
  [self.jobLock unlock];
  resolve(@YES);
}

// 代理认证（账密可选）
- (void)URLSession:(NSURLSession *)session
              task:(NSURLSessionTask *)task
didReceiveChallenge:(NSURLAuthenticationChallenge *)challenge
 completionHandler:(void (^)(NSURLSessionAuthChallengeDisposition, NSURLCredential * _Nullable))completionHandler
{
  if (challenge.protectionSpace.isProxy &&
      [challenge.protectionSpace.authenticationMethod isEqualToString:NSURLAuthenticationMethodHTTPBasic]) {
    NSDictionary *proxy = [[NSUserDefaults standardUserDefaults] objectForKey:@"lmcp.proxy"];
    if ([proxy[@"user"] length]) {
      NSURLCredential *cred = [NSURLCredential credentialWithUser:proxy[@"user"]
                                                         password:proxy[@"pass"] ?: @""
                                                      persistence:NSURLCredentialPersistenceForSession];
      completionHandler(NSURLSessionAuthChallengeUseCredential, cred);
      return;
    }
  }
  completionHandler(NSURLSessionAuthChallengePerformDefaultHandling, nil);
}

// 进度：原生 delegate 回调，不受 RN 事件桥影响
- (void)URLSession:(NSURLSession *)session
      downloadTask:(NSURLSessionDownloadTask *)downloadTask
      didWriteData:(int64_t)bytesWritten
 totalBytesWritten:(int64_t)totalBytesWritten
totalBytesExpectedToWrite:(int64_t)totalBytesExpectedToWrite
{
  NSString *jobId = downloadTask.taskDescription;
  [self.jobLock lock];
  NSMutableDictionary *job = [self.jobs objectForKey:jobId];
  if (job) {
    job[@"received"] = @(totalBytesWritten);
    if (totalBytesExpectedToWrite > 0) {
      job[@"total"] = @(totalBytesExpectedToWrite);
    }
  }
  [self.jobLock unlock];
}

// 下载完成：把临时文件搬到目标路径
- (void)URLSession:(NSURLSession *)session
      downloadTask:(NSURLSessionDownloadTask *)downloadTask
didFinishDownloadingToURL:(NSURL *)location
{
  NSString *jobId = downloadTask.taskDescription;
  [self.jobLock lock];
  NSMutableDictionary *job = [self.jobs objectForKey:jobId];
  NSString *dest = job[@"dest"] ?: @"";
  [self.jobLock unlock];
  if (!job || dest.length == 0) {
    return;
  }

  // 校验 1：HTTP 状态码。NSURLSession 对 404/403/5xx 不报 transport error，
  // 错误页会被当成文件下载下来，必须在这里拦住（0kb 假完成的根因）。
  NSHTTPURLResponse *httpResp = [downloadTask.response isKindOfClass:[NSHTTPURLResponse class]]
    ? (NSHTTPURLResponse *)downloadTask.response : nil;
  NSInteger code = httpResp ? httpResp.statusCode : 200;
  if (code < 200 || code >= 300) {
    [self.jobLock lock];
    job[@"state"] = @"error";
    job[@"error"] = [NSString stringWithFormat:@"HTTP %ld（服务器未返回文件）", (long)code];
    [self.jobLock unlock];
    [session finishTasksAndInvalidate];
    return;
  }

  // 校验 2：实际落盘字节数。空文件/错误页绝不标 done。
  NSDictionary *attrs = [[NSFileManager defaultManager] attributesOfItemAtPath:location.path error:nil];
  unsigned long long bytes = [attrs[NSFileSize] unsignedLongLongValue];
  if (bytes < 1024 * 1024) { // 模型文件至少 1MB，小于此视为异常
    [self.jobLock lock];
    job[@"state"] = @"error";
    job[@"error"] = [NSString stringWithFormat:@"下载内容过小（%llu 字节），未落盘", bytes];
    [self.jobLock unlock];
    [session finishTasksAndInvalidate];
    return;
  }

  NSError *err = nil;
  [[NSFileManager defaultManager] removeItemAtPath:dest error:nil];
  [[NSFileManager defaultManager] moveItemAtURL:location
                                          toURL:[NSURL fileURLWithPath:dest]
                                          error:&err];
  [self.jobLock lock];
  if (err) {
    job[@"state"] = @"error";
    job[@"error"] = err.localizedDescription ?: @"移动文件失败";
  } else {
    job[@"state"] = @"done";
    job[@"total"] = @(bytes); // 用真实落盘字节数覆盖，进度条收尾到 100%
    // 下载完整成功，清掉断点缓存，免得下次同名下载误续
    NSString *resumePath = job[@"resumePath"];
    if (resumePath.length) {
      [[NSFileManager defaultManager] removeItemAtPath:resumePath error:nil];
    }
  }
  [self.jobLock unlock];
  [session finishTasksAndInvalidate];
}

// 结束（含取消/错误）：没被标记 done/cancelled 的才算 error
- (void)URLSession:(NSURLSession *)session
              task:(NSURLSessionTask *)task
didCompleteWithError:(NSError *)error
{
  NSString *jobId = task.taskDescription;
  [self.jobLock lock];
  NSMutableDictionary *job = [self.jobs objectForKey:jobId];
  if (job) {
    NSString *state = (NSString *)job[@"state"];
    // 只有在 didFinishDownloadingToURL 之前就中断、state 仍是 downloading 时才在这里收尾。
    // 已经标 done / error / cancelled 的一律不动——尤其不能被 error==nil 覆盖成 done，
    // 那是 0kb 假完成的根因（HTTP 4xx/5xx 时 error 参数就是 nil）。
    if ([state isEqualToString:@"downloading"]) {
      // 断连（切后台被系统挂起、网络掉线等）：尽量攒下 resumeData 供下次续传。
      // NSURLSession 在 error.userInfo 里带 NSURLSessionDownloadTaskResumeData 时能续。
      NSString *resumePath = job[@"resumePath"];
      NSData *rd = error.userInfo[NSURLSessionDownloadTaskResumeData];
      if (resumePath.length && rd.length) {
        [rd writeToFile:resumePath atomically:YES];
      }
      job[@"state"] = @"error";
      job[@"error"] = error ? (error.localizedDescription ?: @"下载失败") : @"连接中断，未完成下载";
    }
    // 任务已彻底结束：释放 session/task 重对象，避免多次下载累积 NSURLSession 泄漏。
    // 保留 state/received/total/error 这些轻量字段，getProgress 在竞态窗口仍能拿到最终状态，
    // 不会返回 unknown 让 JS 轮询永远等。
    [job removeObjectForKey:@"task"];
    [job removeObjectForKey:@"session"];
  }
  [self.jobLock unlock];
  [session finishTasksAndInvalidate];
}

// 聊天附件全屏预览：Quick Look 原生支持图片捏合放大、视频播放、PDF/文本/文档预览与分享。
// 不放 RN 层新依赖，也不把图片塞进 JS 内存（4GB 机型经不起）。
RCT_EXPORT_METHOD(openFile:(NSString *)path
                     title:(NSString *)title
                  resolver:(RCTPromiseResolveBlock)resolve
                  rejecter:(RCTPromiseRejectBlock)reject)
{
  if (!path.length || ![[NSFileManager defaultManager] fileExistsAtPath:path]) {
    reject(@"file_missing", @"文件已不在，可能已被系统清理", nil);
    return;
  }
  dispatch_async(dispatch_get_main_queue(), ^{
    UIViewController *top = LmcpTopViewController();
    if (!top) {
      reject(@"no_vc", @"找不到当前页面，打不开预览", nil);
      return;
    }
    LmcpPreviewSource *src = [LmcpPreviewSource new];
    src.url = [NSURL fileURLWithPath:path];
    src.title = title.length ? title : path.lastPathComponent;
    // 防御：万一上层已经是 Quick Look，先收掉旧的再强持有新数据源，
    // 否则 QLPreviewController.dataSource 是 assign，旧数据源被提前释放会悬空
    if ([top isKindOfClass:[QLPreviewController class]]) {
      [top dismissViewControllerAnimated:NO completion:^{
        self.previewSource = src;
        UIViewController *base = LmcpTopViewController();
        QLPreviewController *next = [QLPreviewController new];
        next.dataSource = src;
        [base presentViewController:next animated:YES completion:^{ resolve(@YES); }];
      }];
      return;
    }
    self.previewSource = src; // 强持有，预览期间别让 ARC 收走数据源
    QLPreviewController *ql = [QLPreviewController new];
    ql.dataSource = src;
    [top presentViewController:ql animated:YES completion:^{
      resolve(@YES);
    }];
  });
}

// ImageIO 直接降采样出小 JPEG：聊天列表只解 240px 缩略图，不把 1200 万像素原图塞进 4GB 内存
RCT_EXPORT_METHOD(makeThumbnail:(NSString *)path
                         toPath:(NSString *)thumbPath
                        maxSize:(NSInteger)maxSize
                       resolver:(RCTPromiseResolveBlock)resolve
                       rejecter:(RCTPromiseRejectBlock)reject)
{
  if (!path.length || !thumbPath.length || ![[NSFileManager defaultManager] fileExistsAtPath:path]) {
    reject(@"file_missing", @"原图不在，生成缩略图失败", nil);
    return;
  }
  NSURL *url = [NSURL fileURLWithPath:path];
  CGImageSourceRef source = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
  if (!source) {
    reject(@"bad_image", @"不是能解码的图片", nil);
    return;
  }
  CGFloat max = maxSize > 0 ? (CGFloat)maxSize : 240.0;
  NSDictionary *opts = @{
    (__bridge NSString *)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
    (__bridge NSString *)kCGImageSourceThumbnailMaxPixelSize: @(max),
    (__bridge NSString *)kCGImageSourceCreateThumbnailWithTransform: @YES,
  };
  CGImageRef cg = CGImageSourceCreateThumbnailAtIndex(source, 0, (__bridge CFDictionaryRef)opts);
  CFRelease(source);
  if (!cg) {
    reject(@"bad_image", @"图片解码失败", nil);
    return;
  }
  UIImage *img = [UIImage imageWithCGImage:cg];
  CGImageRelease(cg);
  #pragma clang diagnostic push
  #pragma clang diagnostic ignored "-Wdeprecated-declarations"
  NSData *data = UIImageJPEGRepresentation(img, 0.7);
  #pragma clang diagnostic pop
  if (!data || ![data writeToFile:thumbPath atomically:YES]) {
    reject(@"write_failed", @"缩略图落盘失败", nil);
    return;
  }
  resolve(thumbPath);
}

@end
