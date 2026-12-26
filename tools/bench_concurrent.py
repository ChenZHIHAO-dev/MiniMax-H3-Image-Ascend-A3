#!/usr/bin/env python3
"""Local closed-loop 4K client: warmup, fixed seeds, PNG validation and wall-clock metrics.

Run python3 tools/bench_concurrent.py --help.
formal_seconds spans the full formal request phase; seconds_per_image divides by completed images.
projected_score is an estimated local formula, not an official evaluation result.
Default prompts are the two public examples; match archived hashes for an exact workload.
"""
import argparse
import base64
import hashlib
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPTS = [ROOT / "examples/zh4k-001.json", ROOT / "examples/zh4k-002.json"]
SCORE_SECONDS = 600.0
_HBM = re.compile(r"^\|\s*\d+\s+\d+\s*\|\s*([0-9A-Fa-f]+:[0-9A-Fa-f:.]+)\s*\|.*?(?<!\d)(\d+)\s*/\s*(\d+)\s*\|\s*$")


def _read_int(*paths):
    """依次尝试多个文件, 返回首个可读到的整数(cgroup v2 与 v1 路径不同)。"""
    for path in paths:
        try:
            return int(Path(path).read_text())
        except (OSError, ValueError):
            continue
    return None


def _read_stat(field, *paths):
    for path in paths:
        try:
            for line in Path(path).read_text().splitlines():
                if line.startswith(field + " "):
                    return int(line.split()[1])
        except (OSError, ValueError):
            continue
    return None


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = int(position), min(int(position) + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def read_host_memory():
    """(cgroup 用量 GiB, cgroup 匿名页 GiB, 主机 MemAvailable GiB), 取不到的字段为 None。"""
    usage = anon = available = None
    usage = _read_int("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes")
    usage = usage / 2**30 if usage is not None else None
    anon = _read_stat("anon", "/sys/fs/cgroup/memory.stat", "/sys/fs/cgroup/memory/memory.stat")
    anon = anon / 2**30 if anon is not None else None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) / 2**20
                break
    except (OSError, ValueError):
        pass
    return usage, anon, available


def read_hbm():
    """{bus_id: used_MB}; npu-smi 不可用时返回空字典。"""
    try:
        text = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    found = {}
    for line in text.splitlines():
        match = _HBM.match(line.strip())
        if match and int(match.group(3)) > 0:
            found[match.group(1)] = int(match.group(2))
    return found


class Sampler(threading.Thread):
    """后台资源采样器: samples.append((相对正式阶段起点的秒数, cgroup, anon, available, {bus: hbm_mb}))。"""

    def __init__(self, interval, clock):
        super().__init__(daemon=True)
        self.interval, self.clock = interval, clock
        self.samples, self._halt = [], threading.Event()

    def run(self):
        while not self._halt.is_set():
            usage, anon, available = read_host_memory()
            self.samples.append((time.perf_counter() - self.clock(), usage, anon, available, read_hbm()))
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()


_CFG = {"throttle": None}  # --throttle-mbps: 客户端每秒最多读取的字节数, None 表示不限速


def _read_body(response, prefix=b""):
    """读取响应体; 设置了 --throttle-mbps 时按 1 MiB 分块限速读取, 模拟慢网络的评测客户端。"""
    throttle = _CFG["throttle"]
    if throttle is None:
        return prefix + response.read()
    chunks, budget = [prefix], throttle - len(prefix)  # 令牌桶: 初始预算 1 秒, 读出多少扣多少, 透支后睡眠补齐
    while True:
        chunk = response.read(1 << 20)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)
        budget -= len(chunk)
        if budget < 0:
            time.sleep(-budget / throttle)
            budget = 0.0


def send(base_url, item, seed, save_path, record):
    body = {"model": "MiniMax-H3-Image", "prompt": item["text"], **dict(item["extra"], seed=seed)}
    request = urllib.request.Request(base_url.rstrip("/") + "/v1/images/generations", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    start = time.perf_counter()
    record["start"] = start
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            record["response_headers_s"] = time.perf_counter() - start
            # HTTPResponse.peek leaves the prefix buffered, avoiding a full body copy.
            peek = getattr(response, "peek", None)
            first_byte = b"" if peek else response.read(1)
            if (peek(1) if peek else first_byte):
                record["first_body_byte_s"] = time.perf_counter() - start
            payload = _read_body(response, first_byte)
            record["body_read_s"] = time.perf_counter() - start
            record["http_status"] = response.status
    except urllib.error.HTTPError as error:
        record.update(error=f"HTTP {error.code}: {error.read().decode(errors='replace')[:300]}", end=time.perf_counter())
        return
    except (urllib.error.URLError, OSError) as error:
        record.update(error=f"network: {error}", end=time.perf_counter())
        return
    # 兼容旧报告：ttfb_s 历史上表示完整响应读取结束，不更改其边界。
    record["ttfb_s"] = time.perf_counter() - start
    try:
        obj = json.loads(payload)
    except ValueError:
        record.update(error="invalid JSON", end=time.perf_counter())
        return
    if "error" in obj or not obj.get("data"):
        record.update(error=f"service: {str(obj.get('error'))[:300]}", end=time.perf_counter())
        return
    png = base64.b64decode(obj["data"][0]["b64_json"])
    if len(png) < 24 or png[:8] != b'\x89PNG\r\n\x1a\n' or png[12:16] != b'IHDR' or int.from_bytes(png[16:20], 'big') != 4096 or int.from_bytes(png[20:24], 'big') != 4096:
        record.update(error='expected 4096x4096 PNG', end=time.perf_counter())
        return
    record.update(png_bytes=len(png), png_md5=hashlib.md5(png).hexdigest())
    if save_path is not None:
        save_path.write_bytes(png)
    record["end"] = time.perf_counter()
    # 完整正文读完后的关闭、JSON/Base64、MD5 和可选保存，仍计入原总延迟。
    record["client_after_body_s"] = record["end"] - start - record["body_read_s"]


def summarize(records, wall, sampler, args):
    done = [r for r in records if "error" not in r]
    errors = [r for r in records if "error" in r]
    latencies = [r["end"] - r["start"] for r in done]
    report = {
        "label": args.label, "concurrency": args.concurrency, "warmup": args.warmup, "requests": len(records),
        "ok": len(done), "errors": errors,
        "formal_seconds": round(wall, 6) if done else None,
        "images_per_minute": round(len(done) / wall * 60, 6) if wall > 0 else None,
        "seconds_per_image": round(wall / len(done), 6) if done else None,
        "projected_score": round(100 * (1 - wall / SCORE_SECONDS), 6) if done else None,
        "latency_s": ({key: round(value, 3) for key, value in
                       (("min", min(latencies)), ("p50", percentile(latencies, 0.5)), ("p95", percentile(latencies, 0.95)),
                        ("max", max(latencies)), ("avg", statistics.fmean(latencies)), ("sum", sum(latencies)))}
                      if latencies else {}),
        "ttfb_s": ({key: round(value, 3) for key, value in
                    (("min", min(r["ttfb_s"] for r in done)), ("max", max(r["ttfb_s"] for r in done)))}
                   if done and all("ttfb_s" in r for r in done) else {}),
        "timing_schema": "v2_explicit_body_boundaries",
        "ttfb_s_semantics": "legacy_body_read_complete_including_response_close",
        "client_after_body_s_semantics": "response_close_json_base64_md5_optional_save_included_in_latency",
        "response_timing_s": {
            field: {key: round(fn([r[field] for r in done if field in r]), 3)
                    for key, fn in (("min", min), ("max", max))}
            for field in ("response_headers_s", "first_body_byte_s", "body_read_s", "client_after_body_s")
            if done and all(field in r for r in done)
        },
        "png_bytes": sorted({r["png_bytes"] for r in done}),
        "png_md5": [r.get("png_md5") for r in records],
    }
    formal_start_s = getattr(args, "_formal_start_s", 0.0)
    formal = [s for s in sampler.samples if formal_start_s <= s[0] <= formal_start_s + wall]
    if formal:
        buses = sorted({bus for s in formal for bus in s[4]})

        def peak(index, fn):
            values = [s[index] for s in formal if s[index] is not None]
            return round(fn(values), 2) if values else None

        report["resources_formal_phase"] = {
            "samples": len(formal),
            "cgroup_usage_gb_peak": peak(1, max),
            "cgroup_anon_gb_peak": peak(2, max),
            "host_available_gb_min": peak(3, min),
            "hbm_mb_peak_per_device": {bus: max(s[4][bus] for s in formal if bus in s[4]) for bus in buses},
        }
    report["timeline"] = [{"index": r["index"], "client": r["client"], "name": r["name"], "seed": r["seed"],
                           "start_s": round(r["start"] - args._t0, 3), "end_s": round(r.get("end", r["start"]) - args._t0, 3),
                           "elapsed_s": round(r.get("end", r["start"]) - r["start"], 3), "png_md5": r.get("png_md5"),
                           **{field: round(r[field], 3) for field in
                              ("response_headers_s", "first_body_byte_s", "body_read_s", "ttfb_s", "client_after_body_s") if field in r},
                           **({"error": r["error"]} if "error" in r else {})}
                          for r in sorted(records, key=lambda r: r["index"])]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://localhost:18089")
    parser.add_argument("--out", required=True, help="实验目录(约定 local/runs/<tag>)")
    parser.add_argument("--concurrency", type=int, default=5, help="闭环并发客户端数")
    parser.add_argument("--warmup", type=int, default=1, help="预热请求数(不计入指标)")
    parser.add_argument("--requests", type=int, default=15, help="正式请求数")
    parser.add_argument("--prompt", action="append", help="题目 JSON, 可重复; 默认轮换 examples/zh4k-001 与 zh4k-002")
    parser.add_argument("--label", default="", help="运行配置说明, 如 '8 cores c=5'")
    parser.add_argument("--save-images", action="store_true", help="保存 PNG(默认只记 md5 与字节数)")
    parser.add_argument("--interval", type=float, default=1.0, help="资源采样间隔秒")
    parser.add_argument("--throttle-mbps", type=float, default=None, help="客户端读取响应限速 MB/s(模拟慢网络)")
    args = parser.parse_args()
    _CFG["throttle"] = args.throttle_mbps and args.throttle_mbps * 1e6
    if args.concurrency < 1 or args.requests < 1:
        raise SystemExit("错误: --concurrency 与 --requests 必须 >= 1")
    out = Path(args.out)
    if not out.resolve().is_relative_to((ROOT / "local/runs").resolve()):
        print(f"警告: 输出目录不在 local/runs/ 下: {out}", file=sys.stderr)
    if (out / "bench_report.json").exists():
        raise SystemExit(f"错误: {out / 'bench_report.json'} 已存在, 请使用新的实验目录")
    out.mkdir(parents=True, exist_ok=True)
    if args.save_images:
        (out / "images").mkdir(exist_ok=True)
    prompts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in (args.prompt or DEFAULT_PROMPTS)]
    names = [item.get("session_id") or f"prompt-{i}" for i, item in enumerate(prompts)]

    queue = []
    for index in range(args.warmup + args.requests):
        item_index = index % len(prompts)
        # 正式请求按序号固定 seed: 各臂同序号同 prompt 同 seed, 结果可逐张比对。
        seed = int(prompts[item_index]["extra"]["seed"]) + 1000 * (index // len(prompts) + 1) + index
        phase = "warmup" if index < args.warmup else "formal"
        queue.append({"index": index, "phase": phase, "name": names[item_index], "item": prompts[item_index], "seed": seed})
    lock, next_index, records, clock, allowed = threading.Lock(), [0], [], [None], ["warmup"]

    def worker(client):
        while True:
            with lock:
                # 每个阶段只取本阶段的请求: 预热客户端做完预热即退出, 正式请求留给并发客户端。
                if next_index[0] >= len(queue) or queue[next_index[0]]["phase"] != allowed[0]:
                    return
                entry = queue[next_index[0]]
                next_index[0] += 1
            save_path = None
            if args.save_images and entry["phase"] == "formal":
                save_path = out / "images" / f"formal-{entry['index'] - args.warmup:02d}-{entry['name']}.png"
            record = dict(index=entry["index"], phase=entry["phase"], client=client, name=entry["name"], seed=entry["seed"])
            records.append(record)
            send(args.base_url, entry["item"], entry["seed"], save_path, record)
            elapsed = f"{record['end'] - record['start']:.2f}s" if "end" in record else ""
            print(f"BENCH {entry['phase']} #{entry['index']:<2d} client={client} {entry['name']} seed={entry['seed']} "
                  f"{record.get('error') or elapsed}", flush=True)

    def launch(count):
        threads = [threading.Thread(target=worker, args=(client,)) for client in range(count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    launch(1)  # 预热: 单客户端串行
    allowed[0] = "formal"
    args._t0 = None
    sampler = Sampler(args.interval, lambda: clock[0])
    # 正式阶段: 并发客户端在同一个屏障后同时发出第一条请求。
    barrier = threading.Barrier(args.concurrency)

    def starter(client):
        barrier.wait()
        worker(client)

    clock[0] = time.perf_counter()
    sampler.start()
    started = time.perf_counter()
    args._formal_start_s = started - clock[0]
    threads = [threading.Thread(target=starter, args=(client,)) for client in range(args.concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - started
    time.sleep(args.interval + 0.2)  # 再采一次收尾阶段的资源
    sampler.stop()
    sampler.join(timeout=30)
    args._t0 = clock[0]
    formal_records = [r for r in records if r["phase"] == "formal"]
    report = summarize(formal_records, wall, sampler, args)
    report["warmup_records"] = [{"elapsed_s": round(r.get("end", r["start"]) - r["start"], 3), **({"error": r["error"]} if "error" in r else {})}
                                for r in records if r["phase"] == "warmup"]
    report["resource_samples"] = [{"t_s": round(s[0], 2), "cgroup_usage_gb": s[1], "cgroup_anon_gb": s[2],
                                   "host_available_gb": s[3], "hbm_mb": s[4]} for s in sampler.samples]
    (out / "bench_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\n=== {args.label} concurrency={args.concurrency}")
    print(f"formal_seconds={report['formal_seconds']} images_per_minute={report['images_per_minute']} "
          f"seconds_per_image={report['seconds_per_image']} projected_score={report['projected_score']}")
    print(f"latency_s={report['latency_s']} ttfb_s={report['ttfb_s']} errors={len(report['errors'])}")
    print(f"resources={report.get('resources_formal_phase')}")
    print(f"wrote {out / 'bench_report.json'}", file=sys.stderr)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
