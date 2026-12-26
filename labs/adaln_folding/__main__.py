"""Run from repository root: python -m labs.adaln_folding --help."""
from __future__ import annotations

import argparse
import gc
import statistics
from typing import Any

from labs.common import paired_order, select_device, write_results


def reorder(value: Any, modalities: int, expand: int, hidden: int) -> Any:
    return (value.view(value.shape[0], modalities, expand, hidden)
            .permute(0, 2, 1, 3).contiguous().view(value.shape[0], -1))


def checked_step(step: int, steps: int) -> int:
    if isinstance(step, bool) or not isinstance(step, int) or not 0 <= step < steps:
        raise ValueError("off-catalog synthetic step")
    return step


def run(args: argparse.Namespace) -> dict[str, Any]:
    ctx = select_device(args.device)
    torch = ctx.torch
    if torch is None:
        raise RuntimeError("AdaLN lab needs PyTorch, including for CPU")
    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    out_dim = args.hidden * args.modalities * args.expand
    with torch.inference_mode():
        x = (torch.randn(args.steps, args.dim) * .1).to(ctx.device, dtype)
        weight = (torch.randn(out_dim, args.dim) * args.dim ** -.5).to(ctx.device, dtype)
        bias = (torch.randn(out_dim) * .01).to(ctx.device, dtype)
        dynamic_live = ctx.telemetry()
        table = None

        def precompute() -> None:
            nonlocal table
            table = reorder(torch.nn.functional.linear(x, weight, bias),
                            args.modalities, args.expand, args.hidden)

        setup = ctx.measure(precompute)

        def dynamic(step: int) -> Any:
            checked_step(step, args.steps)
            return reorder(torch.nn.functional.linear(x[step:step + 1], weight, bias),
                           args.modalities, args.expand, args.hidden)[0]

        def lookup(step: int) -> Any:
            return table[checked_step(step, args.steps)]

        checks = []
        for step in range(args.steps):
            a, b = dynamic(step), lookup(step)
            checks.append({"step": step, "bit_equal": torch.equal(a, b),
                           "max_abs": float((a.float() - b.float()).abs().max().cpu())})
        del a, b
        rejected = []
        for invalid in (-1, args.steps, 99):
            try:
                lookup(invalid)
            except ValueError:
                rejected.append(invalid)
        rows = []
        for block, arm in paired_order(args.blocks):
            fn = dynamic if arm == "A" else lookup

            def cycle() -> None:
                for step in range(args.steps):
                    fn(step)

            for _ in range(args.warmup):
                cycle()
            for sample in range(args.samples):
                rows.append({"block": block, "arm": arm,
                             "mode": "dynamic" if arm == "A" else "lookup",
                             "sample": sample, **ctx.measure(cycle)})
        before_release = ctx.telemetry()
        weight = bias = None
        gc.collect()
        after_release = ctx.telemetry()
        metadata = {"scope": "synthetic_single_projection_component_only",
                    "requested_device": args.device, "selected_device": ctx.name,
                    "torch": str(torch.__version__), "seed": args.seed,
                    "shape": {"steps": args.steps, "input": args.dim, "output": out_dim,
                              "hidden": args.hidden, "modalities": args.modalities,
                              "expand": args.expand}, "dtype": args.dtype,
                    "checks": checks, "rejected_off_catalog": rejected,
                    "precompute": setup, "theoretical_table_bytes": table.numel() * table.element_size(),
                    "dynamic_live": dynamic_live, "before_release": before_release,
                    "after_release": after_release,
                    "median_wall_ms": {mode: statistics.median(r["wall_ms"] for r in rows
                                                              if r["mode"] == mode)
                                       for mode in ("dynamic", "lookup")}}
        write_results(args.output, metadata, rows)
        return metadata


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--device", choices=("auto", "cpu", "cuda", "npu"), default="auto")
    result.add_argument("--output", required=True)
    result.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    for name, default in (("hidden", 16), ("dim", 8), ("modalities", 3), ("expand", 6),
                          ("steps", 6), ("blocks", 2), ("samples", 8), ("warmup", 2)):
        result.add_argument("--" + name, type=int, default=default)
    result.add_argument("--seed", type=int, default=20261221)
    return result


def main() -> None:
    args = parser().parse_args()
    if any(getattr(args, key) < 1 for key in
           ("hidden", "dim", "modalities", "expand", "steps", "blocks", "samples")):
        raise SystemExit("shape, blocks and samples must be positive")
    if args.warmup < 0:
        raise SystemExit("warmup must be nonnegative")
    try:
        result = run(args)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    print(f"selected_device={result['selected_device']}; output={args.output}")


if __name__ == "__main__":
    main()
