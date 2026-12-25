#!/usr/bin/env python3
"""
lmcp Termux / proot-distro 桥接端：把手机里的 Linux 工作区暴露成 MCP Streamable HTTP 服务。

用法（Termux + proot-distro 的 Ubuntu 里）：
    python3 mcp_bridge.py --port 8765 --workspace /root/workspace

然后在 App 的 MCP 页添加：http://127.0.0.1:8765/mcp
（Android 版 network_security_config.xml 已放行 127.0.0.1 明文 HTTP）

设计约束：
- 只监听 127.0.0.1，不暴露到局域网；可选 LMCP_BRIDGE_TOKEN 做 Bearer 校验
- 文件工具 list_dir / read_file / write_file / run_cmd 与 App 内置 AGENT_TOOLS 语义对齐，
  2B 小模型不用重新学协议；硬件工具走 Termux:API 白名单（全部 shell=False）
- 所有路径 realpath 后锁死在 workspace 内，禁止 .. 与符号链接逃逸
- 单条输出截断 1200 字符，与 App 侧 formatObservation 对齐，防撑爆 2048 上下文
- 零第三方依赖，Python 标准库即可（Termux 自带 python）

Termux:API 准备（无需 root）：
    1. 安装官方插件 App「Termux:API」并授权
    2. Termux 里 pkg install termux-api
    3. proot-distro 里把宿主命令挂进 PATH：
       export PATH=/data/data/com.termux/files/usr/bin:$PATH
    4. 摄像头/定位属敏感能力，启动桥接时加 --allow-sensitive 才暴露
       （App 侧每次 MCP 调用仍会弹高风险确认；此开关是防误触护栏，不是沙箱）
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_OUT = 1200
MAX_CMD_SEC = 15
TERMUX_CMD_SEC = 20
MAX_TERMUX_TEXT = 500
PROTOCOL_VERSION = '2025-06-18'
TERMUX_BIN_DIR = '/data/data/com.termux/files/usr/bin'

ARGS = None
TOKEN = os.environ.get('LMCP_BRIDGE_TOKEN', '').strip()
SESSIONS = set()
LOCK = threading.Lock()

VOLUME_STREAMS = {'music', 'ring', 'alarm', 'notification', 'system', 'call', 'DTMF'}
SENSOR_NAME_RE = re.compile(r'^[A-Za-z0-9_ ,.+-]{1,80}$')


def truncate(s: str) -> str:
    s = s.replace('\x00', '')
    return s if len(s) <= MAX_OUT else f'{s[:MAX_OUT]}…[truncated]'


def fail(msg: str):
    return {'content': [{'type': 'text', 'text': truncate(msg)}], 'isError': True}


def ok(msg: str):
    return {'content': [{'type': 'text', 'text': truncate(msg)}], 'isError': False}


def safe_path(rel: str) -> Path:
    root = Path(ARGS.workspace).resolve()
    # 相对路径拼在 workspace 下；绝对路径也只允许落在 workspace 内
    p = (root / rel) if not os.path.isabs(rel) else Path(rel)
    real = p.resolve()
    if real != root and root not in real.parents:
        raise ValueError(f'路径越出工作区：{rel}')
    return real


def tool_list_dir(a: dict):
    p = safe_path(str(a.get('path') or '.'))
    if not p.is_dir():
        return fail(f'目录不存在：{a.get("path") or "."}')
    items = []
    for e in sorted(p.iterdir(), key=lambda x: x.name):
        items.append(f'{"d" if e.is_dir() else "f"} {e.name}')
    return ok('\n'.join(items) if items else '(空目录)')


def tool_read_file(a: dict):
    p = safe_path(str(a.get('path') or ''))
    if not p.is_file():
        return fail(f'文件不存在：{a.get("path")}')
    try:
        return ok(p.read_text(encoding='utf-8', errors='replace'))
    except OSError as e:
        return fail(f'读取失败：{e}')


def tool_write_file(a: dict):
    path = str(a.get('path') or '')
    content = str(a.get('content') or '')
    if not path:
        return fail('缺少 path')
    p = safe_path(path)
    if p.exists() and p.is_dir():
        return fail(f'目标是目录，不能写文件：{path}')
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding='utf-8')
        return ok(f'已写入 {path}（{len(content)} 字符）')
    except OSError as e:
        return fail(f'写入失败：{e}')


def tool_run_cmd(a: dict):
    cmd = str(a.get('command') or '').strip()
    if not cmd:
        return fail('缺少 command')
    # 明显越狱命令在桥接端也挡一道，App 侧另有高风险确认弹窗
    if re.search(r'(^|[;&|]\s*)rm\s+-[a-zA-Z]*r[a-zA-Z]*\s+/(\s|$|\*)', cmd):
        return fail('拒绝执行根目录删除命令')
    try:
        cp = subprocess.run(
            cmd,
            shell=True,
            cwd=str(ARGS.workspace),
            capture_output=True,
            text=True,
            timeout=MAX_CMD_SEC,
            errors='replace',
        )
        out = (cp.stdout + ('\n' + cp.stderr if cp.stderr else '')).strip()
        return ok(f'exit={cp.returncode}\n{out if out else "(无输出)"}')
    except subprocess.TimeoutExpired:
        return fail(f'命令超时（{MAX_CMD_SEC} 秒）')
    except OSError as e:
        return fail(f'执行失败：{e}')


# ---------- Termux:API 硬件工具（白名单 argv，全部 shell=False） ----------

def termux_bin(name: str):
    """优先 PATH，其次 Termux 宿主 bin 目录（proot-distro 里常没配 PATH）。"""
    found = shutil.which(name)
    if found:
        return found
    p = os.path.join(TERMUX_BIN_DIR, name)
    return p if os.path.isfile(p) and os.access(p, os.X_OK) else None


def run_termux(name: str, argv: list, timeout: int = TERMUX_CMD_SEC):
    bin_path = termux_bin(name)
    if not bin_path:
        return fail(
            f'未找到 {name}：请先装 Termux:API 插件 App + pkg install termux-api，'
            f'并把宿主 bin 加进 PATH（/data/data/com.termux/files/usr/bin）'
        )
    try:
        cp = subprocess.run(
            [bin_path, *argv],
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            errors='replace',
        )
        out = (cp.stdout + ('\n' + cp.stderr if cp.stderr else '')).strip()
        return ok(f'exit={cp.returncode}\n{out if out else "(无输出)"}')
    except subprocess.TimeoutExpired:
        return fail(f'{name} 超时（{timeout} 秒）')
    except OSError as e:
        return fail(f'执行失败：{e}')


def as_int(val, default, lo, hi, field):
    if val is None or val == '':
        return default, None
    try:
        n = int(val)
    except (TypeError, ValueError):
        return None, f'{field} 必须是 {lo}~{hi} 的整数'
    if n < lo or n > hi:
        return None, f'{field} 必须在 {lo}~{hi} 之间'
    return n, None


def as_bool(val, default=False):
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ('1', 'true', 'yes', 'on')
    return default


def as_text(val, field, required=True):
    s = str(val or '').strip()
    if required and not s:
        return None, f'缺少 {field}'
    if len(s) > MAX_TERMUX_TEXT:
        return None, f'{field} 不能超过 {MAX_TERMUX_TEXT} 字符'
    return s, None


def tool_termux_battery(a: dict):
    return run_termux('termux-battery-status', [])


def tool_termux_vibrate(a: dict):
    ms, err = as_int(a.get('ms'), 180, 50, 5000, 'ms')
    if err:
        return fail(err)
    argv = ['-d', str(ms)]
    if as_bool(a.get('force')):
        argv.append('-f')
    return run_termux('termux-vibrate', argv)


def tool_termux_sensors(a: dict):
    sensor = str(a.get('sensor') or 'all').strip()
    if sensor == 'list':
        return run_termux('termux-sensor', ['-l'])
    if not SENSOR_NAME_RE.match(sensor):
        return fail('sensor 名称不合法（允许字母数字和逗号/空格）')
    count, err = as_int(a.get('count'), 1, 1, 10, 'count')
    if err:
        return fail(err)
    return run_termux('termux-sensor', ['-s', sensor, '-n', str(count)])


def tool_termux_torch(a: dict):
    state = str(a.get('state') or '').strip().lower()
    if state not in ('on', 'off'):
        return fail('state 只能是 on 或 off')
    return run_termux('termux-torch', [state])


def tool_termux_camera(a: dict):
    rel = str(a.get('path') or '.camera/photo.jpg').strip()
    if not rel.lower().endswith('.jpg'):
        return fail('拍照路径必须以 .jpg 结尾')
    try:
        p = safe_path(rel)
    except ValueError as e:
        return fail(str(e))
    cam, err = as_int(a.get('camera'), 0, 0, 5, 'camera')
    if err:
        return fail(err)
    p.parent.mkdir(parents=True, exist_ok=True)
    res = run_termux('termux-camera-photo', ['-c', str(cam), str(p)])
    if res['isError']:
        return res
    try:
        size = p.stat().st_size if p.exists() else 0
    except OSError:
        size = 0
    return ok(f'已拍照：{rel}（{size} 字节）')


def tool_termux_location(a: dict):
    provider = str(a.get('provider') or 'network').strip().lower()
    if provider not in ('gps', 'network', 'passive'):
        return fail('provider 只能是 gps / network / passive')
    argv = ['-p', provider]
    if as_bool(a.get('last'), True):
        argv.append('-r')
    return run_termux('termux-location', argv)


def tool_termux_clipboard(a: dict):
    action = str(a.get('action') or 'get').strip().lower()
    if action == 'get':
        return run_termux('termux-clipboard-get', [])
    if action == 'set':
        text, err = as_text(a.get('text'), 'text')
        if err:
            return fail(err)
        return run_termux('termux-clipboard-set', [text])
    return fail('action 只能是 get 或 set')


def tool_termux_tts(a: dict):
    text, err = as_text(a.get('text'), 'text')
    if err:
        return fail(err)
    return run_termux('termux-tts-speak', [text])


def tool_termux_notification(a: dict):
    title, err = as_text(a.get('title'), 'title', required=False)
    if err:
        return fail(err)
    content, err = as_text(a.get('content'), 'content')
    if err:
        return fail(err)
    argv = ['--title', title or 'lmcp', '--content', content]
    return run_termux('termux-notification', argv)


def tool_termux_volume(a: dict):
    stream = str(a.get('stream') or 'music').strip()
    if stream not in VOLUME_STREAMS:
        return fail(f'stream 只能是：{", ".join(sorted(VOLUME_STREAMS))}')
    argv = [stream]
    if a.get('level') is not None and a.get('level') != '':
        level, err = as_int(a.get('level'), None, 0, 15, 'level')
        if err:
            return fail(err)
        argv.append(str(level))
    return run_termux('termux-volume', argv)


def tool_termux_brightness(a: dict):
    level, err = as_int(a.get('level'), None, 0, 255, 'level')
    if err:
        return fail(err)
    if level is None:
        return fail('缺少 level（0~255）')
    return run_termux('termux-brightness', [str(level)])


def tool_termux_wifi(a: dict):
    return run_termux('termux-wifi-connectioninfo', [])


TOOLS = [
    {
        'name': 'list_dir',
        'description': '列出 Linux 工作区里的目录内容。path 相对工作区，空字符串表示根目录。',
        'inputSchema': {'type': 'object', 'properties': {'path': {'type': 'string'}}},
    },
    {
        'name': 'read_file',
        'description': '读取工作区里的文本文件，path 相对工作区。',
        'inputSchema': {
            'type': 'object',
            'properties': {'path': {'type': 'string'}},
            'required': ['path'],
        },
    },
    {
        'name': 'write_file',
        'description': '在工作区里写文本文件，path 相对工作区，父目录会自动创建。',
        'inputSchema': {
            'type': 'object',
            'properties': {'path': {'type': 'string'}, 'content': {'type': 'string'}},
            'required': ['path', 'content'],
        },
    },
    {
        'name': 'run_cmd',
        'description': '在 Linux 工作区里执行一条 shell 命令（15 秒超时），可跑 python/git/curl/grep 等。',
        'inputSchema': {
            'type': 'object',
            'properties': {'command': {'type': 'string'}},
            'required': ['command'],
        },
    },
    # ---- Termux:API 硬件能力（需装 Termux:API 插件 App）----
    {
        'name': 'termux_battery',
        'description': '读手机电量、温度、充电状态和电池健康。无参数。',
        'inputSchema': {'type': 'object', 'properties': {}},
    },
    {
        'name': 'termux_vibrate',
        'description': '让手机震动。ms 为毫秒（50~5000，默认 180），force=true 无视静音。',
        'inputSchema': {
            'type': 'object',
            'properties': {'ms': {'type': 'integer'}, 'force': {'type': 'boolean'}},
        },
    },
    {
        'name': 'termux_sensors',
        'description': '读运动/环境传感器。sensor="list" 列出可用传感器，否则如 "accelerometer,gyroscope" 或 "all"；count 1~10。',
        'inputSchema': {
            'type': 'object',
            'properties': {'sensor': {'type': 'string'}, 'count': {'type': 'integer'}},
        },
    },
    {
        'name': 'termux_torch',
        'description': '开关手电筒。state 填 on 或 off。',
        'inputSchema': {
            'type': 'object',
            'properties': {'state': {'type': 'string'}},
            'required': ['state'],
        },
    },
    {
        'name': 'termux_camera',
        'description': '调用后置摄像头拍照并存进工作区（敏感能力，需 --allow-sensitive）。path 相对工作区且以 .jpg 结尾，camera 为镜头编号 0~5。',
        'inputSchema': {
            'type': 'object',
            'properties': {'path': {'type': 'string'}, 'camera': {'type': 'integer'}},
        },
    },
    {
        'name': 'termux_location',
        'description': '读手机定位（敏感能力，需 --allow-sensitive）。provider 填 gps / network / passive，last=true 只读上次缓存不重新定位。',
        'inputSchema': {
            'type': 'object',
            'properties': {'provider': {'type': 'string'}, 'last': {'type': 'boolean'}},
        },
    },
    {
        'name': 'termux_clipboard',
        'description': '读写系统剪贴板。action 填 get 或 set；set 时传 text（≤500 字符）。',
        'inputSchema': {
            'type': 'object',
            'properties': {'action': {'type': 'string'}, 'text': {'type': 'string'}},
        },
    },
    {
        'name': 'termux_tts',
        'description': '让手机语音朗读一段文字（≤500 字符）。',
        'inputSchema': {
            'type': 'object',
            'properties': {'text': {'type': 'string'}},
            'required': ['text'],
        },
    },
    {
        'name': 'termux_notification',
        'description': '发一条系统通知。content 必填，title 可选。',
        'inputSchema': {
            'type': 'object',
            'properties': {'title': {'type': 'string'}, 'content': {'type': 'string'}},
            'required': ['content'],
        },
    },
    {
        'name': 'termux_volume',
        'description': '读或设音量。stream 填 music/ring/alarm/notification/system/call/DTMF；level 0~15 省略则只读。',
        'inputSchema': {
            'type': 'object',
            'properties': {'stream': {'type': 'string'}, 'level': {'type': 'integer'}},
        },
    },
    {
        'name': 'termux_brightness',
        'description': '设屏幕亮度，level 为 0~255 的整数。',
        'inputSchema': {
            'type': 'object',
            'properties': {'level': {'type': 'integer'}},
            'required': ['level'],
        },
    },
    {
        'name': 'termux_wifi',
        'description': '读当前 Wi-Fi 连接信息（SSID/IP/信号等）。无参数。',
        'inputSchema': {'type': 'object', 'properties': {}},
    },
]
HANDLERS = {
    'list_dir': tool_list_dir,
    'read_file': tool_read_file,
    'write_file': tool_write_file,
    'run_cmd': tool_run_cmd,
    'termux_battery': tool_termux_battery,
    'termux_vibrate': tool_termux_vibrate,
    'termux_sensors': tool_termux_sensors,
    'termux_torch': tool_termux_torch,
    'termux_camera': tool_termux_camera,
    'termux_location': tool_termux_location,
    'termux_clipboard': tool_termux_clipboard,
    'termux_tts': tool_termux_tts,
    'termux_notification': tool_termux_notification,
    'termux_volume': tool_termux_volume,
    'termux_brightness': tool_termux_brightness,
    'termux_wifi': tool_termux_wifi,
}
SENSITIVE_TOOLS = {'termux_camera', 'termux_location'}
TERMUX_CMD = {
    'termux_battery': 'termux-battery-status',
    'termux_vibrate': 'termux-vibrate',
    'termux_sensors': 'termux-sensor',
    'termux_torch': 'termux-torch',
    'termux_camera': 'termux-camera-photo',
    'termux_location': 'termux-location',
    'termux_clipboard': 'termux-clipboard-get',
    'termux_tts': 'termux-tts-speak',
    'termux_notification': 'termux-notification',
    'termux_volume': 'termux-volume',
    'termux_brightness': 'termux-brightness',
    'termux_wifi': 'termux-wifi-connectioninfo',
}


def visible_tools():
    if ARGS and ARGS.allow_sensitive:
        return TOOLS
    return [t for t in TOOLS if t['name'] not in SENSITIVE_TOOLS]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write('[bridge] ' + (fmt % args) + '\n')

    def send_json(self, obj, status=200, sid=None):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        if sid:
            self.send_header('Mcp-Session-Id', sid)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path.split('?')[0] != '/mcp':
            self.send_error(404)
            return
        if TOKEN and self.headers.get('Authorization') != f'Bearer {TOKEN}':
            self.send_error(401)
            return
        try:
            n = int(self.headers.get('Content-Length') or 0)
            req = json.loads(self.rfile.read(n).decode('utf-8'))
        except Exception:
            self.send_error(400)
            return
        method = req.get('method')
        rid = req.get('id')
        params = req.get('params') or {}
        sid = self.headers.get('Mcp-Session-Id')

        if method == 'notifications/initialized':
            self.send_response(204)
            self.end_headers()
            return

        if method == 'initialize':
            sid = uuid.uuid4().hex
            with LOCK:
                SESSIONS.add(sid)
            result = {
                'protocolVersion': PROTOCOL_VERSION,
                'capabilities': {'tools': {}},
                'serverInfo': {'name': 'lmcp-termux-bridge', 'version': '0.1.0'},
            }
        elif method == 'tools/list':
            result = {'tools': visible_tools()}
        elif method == 'tools/call':
            name = str(params.get('name') or '')
            fn = HANDLERS.get(name)
            if not fn:
                result = fail(f'未知工具：{name}')
            elif name in SENSITIVE_TOOLS and not (ARGS and ARGS.allow_sensitive):
                result = fail(f'敏感工具 {name} 未开启：启动桥接时加 --allow-sensitive')
            else:
                try:
                    result = fn(params.get('arguments') or {})
                except ValueError as e:
                    result = fail(str(e))
                except Exception as e:
                    result = fail(f'工具异常：{e}')
        else:
            self.send_json(
                {'jsonrpc': '2.0', 'id': rid,
                 'error': {'code': -32601, 'message': f'method not found: {method}'}},
                sid=sid,
            )
            return

        self.send_json({'jsonrpc': '2.0', 'id': rid, 'result': result}, sid=sid)


def main():
    global ARGS
    ap = argparse.ArgumentParser(description='lmcp Termux/proot-distro MCP 桥接端')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--workspace', default=os.path.expanduser('~/lmcp-workspace'))
    ap.add_argument('--allow-sensitive', action='store_true',
                    help='暴露摄像头/定位工具（默认关闭，需配合 App 高风险确认）')
    ARGS = ap.parse_args()
    Path(ARGS.workspace).mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(('127.0.0.1', ARGS.port), Handler)
    exposed = {t['name'] for t in visible_tools()}
    available = sum(1 for k, cmd in TERMUX_CMD.items() if k in exposed and termux_bin(cmd))
    print(f'[bridge] http://127.0.0.1:{ARGS.port}/mcp  workspace={Path(ARGS.workspace).resolve()}', flush=True)
    print(f'[bridge] tools={len(visible_tools())}  termux-api 可用={available}  allow_sensitive={ARGS.allow_sensitive}', flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == '__main__':
    main()
