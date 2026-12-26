#!/usr/bin/env python3
"""单题冒烟自测: 向运行中的服务发送 examples/ 中的评测请求，保存原始响应与图片并检查。

用法:
    python scripts/smoke.py --request examples/zh4k-001.json --out local/runs/exp-001

安全约束:
  - 拒绝写入已有内容的实验目录，每轮实验使用独立目录(不提供覆盖，防止误删旧证据)；
  - 预建的空实验目录可直接使用；
  - 排他创建 .lock 保证同一目录同一时刻只有一个任务写入(异常退出后如残留锁需手动删除)；
  - 保存实际发送的请求体与本次运行信息(run.json)，不只保存图片和响应。
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--request", default="examples/zh4k-001.json")
    ap.add_argument("--out", default="local/runs/exp-001", help="实验输出目录(每轮独立)")
    ap.add_argument("--model", default="MiniMax-H3-Image", help="须与 start.sh --served-model-name 一致")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        print(f"错误: 实验目录 {out} 已有内容，拒绝写入。每轮实验请使用独立目录。", file=sys.stderr)
        sys.exit(2)
    out.mkdir(parents=True, exist_ok=True)

    lock = out / ".lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print(f"错误: {lock} 已存在，另一任务正在写入该目录"
              f"(若确认无任务可手动删除后重试)。", file=sys.stderr)
        sys.exit(2)
    try:
        os.write(fd, str(os.getpid()).encode())
    finally:
        os.close(fd)

    try:
        run(args, out)
    finally:
        lock.unlink(missing_ok=True)


def run(args, out):
    src = json.loads(Path(args.request).read_text())
    extra = src.get("extra") or {}
    # 题面格式 {"session_id","text","extra":{...}} -> Images API 请求体
    body = {"model": args.model, "prompt": src["text"], **extra}
    (out / "request.json").write_text(json.dumps(body, ensure_ascii=False, indent=1))

    resp_dir, img_dir = out / "responses", out / "images"
    resp_dir.mkdir(exist_ok=True)
    img_dir.mkdir(exist_ok=True)

    url = args.base_url.rstrip("/") + "/v1/images/generations"
    print(f"POST {url}  (session_id={src.get('session_id')})")
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    t0 = time.perf_counter()
    started = datetime.now().isoformat(timespec="seconds")
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            payload = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        (resp_dir / "error.json").write_text(text)
        print(f"错误: HTTP {e.code}\n{text[:2000]}", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as e:
        print(f"错误: 无法连接服务({e.reason})，请确认已运行 ./start.sh", file=sys.stderr)
        sys.exit(1)
    elapsed = time.perf_counter() - t0

    name = src.get("session_id") or "request"
    resp_file = resp_dir / f"{name}.json"
    resp_file.write_bytes(payload)
    print(f"HTTP {status}  端到端 {elapsed:.2f}s  响应 {len(payload) / 2**20:.1f} MiB -> {resp_file}")

    obj = json.loads(payload)
    if "error" in obj:
        print(f"错误: 服务返回业务错误: {obj['error']}", file=sys.stderr)
        sys.exit(1)
    data = obj.get("data") or []
    if not data:
        print("错误: 响应 data 为空", file=sys.stderr)
        sys.exit(1)
    images = []
    for i, item in enumerate(data):
        b64 = (item or {}).get("b64_json")
        if not b64:
            print(f"错误: data[{i}] 无 b64_json", file=sys.stderr)
            sys.exit(1)
        img = img_dir / f"{name}-{i}.png"
        img.write_bytes(base64.b64decode(b64))
        images.append(str(img))
        print(f"已保存图片: {img}")

    # 交给 check_images.py 做严格校验(逐题数量/完整性/尺寸)
    checker = Path(__file__).resolve().parent / "check_images.py"
    count = len(list(resp_dir.glob("*.json")))
    size = int(str(extra.get("size", "4096x4096")).split("x")[0])
    rc = subprocess.run(
        [sys.executable, str(checker), "--json-dir", str(resp_dir),
         "--count", str(count), "--size", str(size), "--n", str(extra.get("n", 1))],
    ).returncode

    run_info = {
        "started_at": started,
        "base_url": args.base_url,
        "model": args.model,
        "request_file": str(args.request),
        "session_id": src.get("session_id"),
        "http_status": status,
        "elapsed_s": round(elapsed, 2),
        "response_bytes": len(payload),
        "images": images,
        "checker_returncode": rc,
    }
    (out / "run.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=1))

    if rc != 0:
        print("错误: 图片校验未通过", file=sys.stderr)
        sys.exit(rc)
    print(f"冒烟自测通过: 单题 {size}x{size}，端到端 {elapsed:.2f}s，运行信息见 {out / 'run.json'}")


if __name__ == "__main__":
    main()
