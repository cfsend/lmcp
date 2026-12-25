#!/usr/bin/env python3
"""
CI 监测：badge 高频探测（不占 GitHub API 额度），状态一变立刻 API 复核详情。
用法：
  python scripts/watch_ci.py                 # 死等直到本次 commit 的 run 结束
  python scripts/watch_ci.py --sha 8a78e63   # 指定要跟的 commit
  python scripts/watch_ci.py --once          # 只查一次当前状态
"""
import argparse
import json
import re
import sys
import time
import urllib.request

REPO = "cfsend/lmcp"
BADGE = f"https://github.com/{REPO}/actions/workflows/ios-build.yml/badge.svg"
API = f"https://api.github.com/repos/{REPO}/actions/runs?per_page=5"
UA = {"User-Agent": "lmcp-ci-watch"}


def fetch(url: str, timeout: int = 15) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def badge_state() -> str:
    """badge SVG 里 'passing'/'failing'/'no status'，不耗 API 额度"""
    try:
        svg = fetch(BADGE)
    except Exception:
        return "?"
    for word in ("passing", "failing", "no status"):
        if word in svg:
            return word
    return "?"


def api_runs():
    try:
        return json.loads(fetch(API))["workflow_runs"]
    except Exception as e:
        print(f"  [api 读失败: {e}]", flush=True)
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sha", default="", help="只跟这个 commit 的 run（短 sha 即可）")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=20, help="badge 探测间隔秒，默认 20")
    ap.add_argument("--api-every", type=int, default=4, help="每 N 轮强制 API 复核一次（防 badge 不变时卡死），默认 4")
    ap.add_argument("--timeout", type=int, default=3600, help="最长等待秒，默认 3600")
    a = ap.parse_args()

    start = time.time()
    last = None
    loop = 0
    target = a.sha[:7] if a.sha else ""
    if target:
        print(f"跟踪 commit {target}（push 后请等 GitHub 收到）", flush=True)

    while True:
        loop += 1
        state = badge_state()
        badge_changed = state != last
        if badge_changed:
            print(f"[{time.strftime('%H:%M:%S')}] badge: {state}", flush=True)
            last = state

        # 不只在 badge 变化时查：定时也查一次。上次 badge 是 passing 时，
        # 新 run 起来 badge 不变，旧逻辑会永远卡在 queued 不报最终结果。
        if badge_changed or loop % a.api_every == 0 or a.once:
            for r in api_runs():
                head = r["head_sha"][:7]
                if target and head != target:
                    continue
                print(
                    f"  run #{r['run_number']} {r['status']} {r['conclusion']} sha={head} id={r['id']}",
                    flush=True,
                )
                if r["status"] == "completed":
                    print("DONE", flush=True)
                    return 0 if r["conclusion"] == "success" else 1
        if a.once:
            return 0
        if time.time() - start > a.timeout:
            print("TIMEOUT（CI 还在跑，macOS runner 排队常见）", flush=True)
            return 2
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
