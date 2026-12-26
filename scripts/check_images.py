#!/usr/bin/env python3
"""检查生成图片的数量、完整性与分辨率，核对评测要求(每题 1 张 4096x4096 PNG)。

两种模式(互斥):
  --dir      检查目录中的 PNG 文件: 逐张完整解码验证
  --json-dir 检查保存的 JSON 响应: 每个文件视为一道题，必须无 error 字段、
             data 列表恰好含 1 项(可用 --n 调整)、b64_json 解码并完整解码通过

退出码: 0 全部通过；1 存在数量/格式/尺寸/内容不符；2 环境缺依赖。
"""
import argparse
import base64
import io
import json
import sys
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    print("错误: 需要 Pillow 完整解码验证图片(pip install pillow)", file=sys.stderr)
    sys.exit(2)


def decode_and_check(data: bytes, size: int):
    """完整解码图片并校验格式与尺寸(能发现截断/损坏/改名的非 PNG 文件)。"""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            fmt, (w, h) = im.format, im.size
    except Exception as e:
        return f"无法完整解码({type(e).__name__}: {e})"
    if fmt != "PNG":
        return f"非 PNG 格式(实际 {fmt})"
    if (w, h) != (size, size):
        return f"尺寸 {w}x{h} != {size}x{size}"
    return None


def check_png_dir(d: Path, size: int):
    problems = []
    names = sorted(p.name for p in d.glob("*.png"))
    if not names:
        problems.append("目录中没有 PNG 文件")
    for name in names:
        problem = decode_and_check((d / name).read_bytes(), size)
        if problem:
            problems.append(f"{name}: {problem}")
            print(f"FAIL {name}: {problem}")
        else:
            print(f"OK   {name}")
    return len(names), problems


def check_json_dir(d: Path, size: int, per_request: int):
    problems = []
    files = sorted(d.glob("*.json"))
    if not files:
        problems.append("目录中没有 JSON 响应文件")
    for p in files:
        try:
            obj = json.loads(p.read_text())
        except Exception as e:
            problems.append(f"{p.name}: JSON 解析失败({e})")
            print(f"FAIL {p.name}: JSON 解析失败")
            continue
        if "error" in obj:
            problems.append(f"{p.name}: 响应含 error 字段: {obj['error']}")
            print(f"FAIL {p.name}: 响应含 error 字段")
            continue
        data = obj.get("data")
        if not isinstance(data, list):
            problems.append(f"{p.name}: 缺少 data 列表")
            print(f"FAIL {p.name}: 缺少 data 列表")
            continue
        if len(data) != per_request:
            problems.append(f"{p.name}: 返回 {len(data)} 张 != 每题要求 {per_request} 张")
            print(f"FAIL {p.name}: 返回 {len(data)} 张")
            continue
        for idx, item in enumerate(data):
            label = f"{p.name}[{idx}]"
            b64 = item.get("b64_json") if isinstance(item, dict) else None
            if not b64:
                problems.append(f"{label}: 非 b64_json 响应")
                print(f"FAIL {label}: 非 b64_json 响应")
                continue
            try:
                raw = base64.b64decode(b64, validate=True)
            except Exception as e:
                problems.append(f"{label}: Base64 解码失败({e})")
                print(f"FAIL {label}: Base64 解码失败")
                continue
            problem = decode_and_check(raw, size)
            if problem:
                problems.append(f"{label}: {problem}")
                print(f"FAIL {label}: {problem}")
            else:
                print(f"OK   {label}")
    return len(files), problems


def main():
    ap = argparse.ArgumentParser(
        description="检查生成图片数量、完整性与分辨率",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dir", help="包含 PNG 文件的目录")
    g.add_argument("--json-dir", help="包含 JSON 响应(b64_json)的目录")
    ap.add_argument("--count", type=int, default=30, help="期望题目/文件数量(默认 30)")
    ap.add_argument("--size", type=int, default=4096, help="期望宽=高边长(默认 4096)")
    ap.add_argument("--n", type=int, default=1, help="每题期望图片数(默认 1)")
    args = ap.parse_args()

    if args.dir:
        got, problems = check_png_dir(Path(args.dir), args.size)
        mode = "PNG 文件"
    else:
        got, problems = check_json_dir(Path(args.json_dir), args.size, args.n)
        mode = "JSON 响应"

    if got != args.count:
        problems.append(f"{mode}数量 {got} != 期望 {args.count}")

    print(f"\n==== {mode}: 共 {got} ====")
    if problems:
        print("不符项:")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print(f"全部通过: {got} 个条目均为有效 {args.size}x{args.size} 图片")


if __name__ == "__main__":
    main()
