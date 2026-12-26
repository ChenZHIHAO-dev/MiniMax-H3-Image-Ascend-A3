#!/usr/bin/env python3
"""在启动大权重前校验 diffusion 配置的计划拓扑。

该检查只验证配置文件声明的拓扑，不替代服务启动后的运行日志验收。
候选 TP2 配置必须满足 WORLD=2、DiT TP=2、SP=1、DP=1、TE TP=2。
"""
import argparse
import subprocess
import sys


def load_args(path):
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; printf "%s\\n" "${SERVE_ARGS[@]}"', "_", str(path)],
        check=True, capture_output=True, text=True,
    )
    return result.stdout.splitlines()


def value(args, flag, default=None):
    try:
        return args[args.index(flag) + 1]
    except (ValueError, IndexError):
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--expect", choices=("baseline", "tp2"), default="baseline")
    args = ap.parse_args()
    values = load_args(args.config)
    world = int(value(values, "--num-gpus", "1"))
    dit_tp = int(value(values, "--tensor-parallel-size", "1"))
    usp = int(value(values, "--usp", "1"))
    ring = int(value(values, "--ring", "1"))
    dp = int(value(values, "--data-parallel-size", "1"))
    te_tp = int(value(values, "--text-encoder-tp-size", "1"))
    actual = {"WORLD": world, "DiT TP": dit_tp, "SP": usp, "ring": ring,
              "DP": dp, "TE TP": te_tp}
    if args.expect == "tp2":
        expected = {"WORLD": 2, "DiT TP": 2, "SP": 1, "ring": 1, "DP": 1, "TE TP": 2}
    else:
        expected = {"WORLD": world, "DiT TP": dit_tp, "SP": usp, "ring": ring,
                    "DP": dp, "TE TP": te_tp}
    print("配置拓扑:", " ".join(f"{k}={v}" for k, v in actual.items()))
    if actual != expected:
        print("拓扑不符合预期:", expected, file=sys.stderr)
        return 2
    print("拓扑前置验收: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
