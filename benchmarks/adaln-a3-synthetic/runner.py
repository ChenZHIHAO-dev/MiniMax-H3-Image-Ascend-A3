"""Synthetic A3 component probe; no checkpoint, time embedder, loader or DP/SP.

Matches winner's BF16 F.linear + [T,mod,expand,H] permutation/table views.
The six random post-SiLU embeddings are synthetic, not official timesteps.
"""
import gc
import hashlib
import json
import statistics
import time

import torch
import torch.nn.functional as F
import torch_npu

torch.manual_seed(20261221)
torch.npu.set_device(0)
device = "npu:0"
hidden, dim, modalities, expand = 5376, 2688, 3, 6
out_dim = hidden * modalities * expand
catalog = tuple(range(6))


def memory():
    torch.npu.synchronize()
    return {"allocated": torch.npu.memory_allocated(),
            "reserved": torch.npu.memory_reserved(),
            "max_allocated": torch.npu.max_memory_allocated()}


def reorder(y):
    return y.view(y.shape[0], modalities, expand, hidden).permute(0, 2, 1, 3).contiguous().view(y.shape[0], -1)


def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    initial = memory()
    # CPU-created tensors make initialization independent of NPU random kernels.
    x = (torch.randn(6, dim) * 0.1).to(device=device, dtype=torch.bfloat16)
    weight = (torch.randn(out_dim, dim) * (dim ** -0.5)).to(device=device, dtype=torch.bfloat16)
    bias = (torch.randn(out_dim) * 0.01).to(device=device, dtype=torch.bfloat16)
    torch.npu.synchronize()
    dynamic_live = memory()
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    torch.npu.reset_peak_memory_stats()
    start.record()
    table = reorder(F.linear(x, weight, bias))
    end.record()
    torch.npu.synchronize()
    precompute_ms = start.elapsed_time(end)
    setup_live = memory()

    def dynamic(step):
        if step not in catalog:
            raise ValueError("off-catalog synthetic step")
        y = reorder(F.linear(x[step:step + 1], weight, bias))
        return tuple(y[0].view(expand, modalities, hidden).unbind(0))

    def lookup(step):
        if step not in catalog:
            raise ValueError("off-catalog synthetic step")
        return tuple(table[step].view(expand, modalities, hidden).unbind(0))

    same_batch = torch.equal(table, reorder(F.linear(x, weight, bias)))
    rows = []
    for step in catalog:
        a, b = torch.stack(dynamic(step)), torch.stack(lookup(step))
        equal = torch.equal(a, b)
        rows.append({"step": step, "bit_equal": equal,
                     "max_abs": float((a.float() - b.float()).abs().max().cpu()),
                     "dynamic_sha256": digest(a), "table_sha256": digest(b)})
    rejected = []
    for invalid in (-1, 6, 99):
        try:
            lookup(invalid)
        except ValueError:
            rejected.append(invalid)
    del a, b

    def measure(fn):
        for _ in range(6):
            for step in catalog:
                result = fn(step)
        torch.npu.synchronize()
        samples = []
        for _ in range(24):
            begin, finish = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            wall = time.perf_counter()
            begin.record()
            for step in catalog:
                result = fn(step)
            finish.record()
            torch.npu.synchronize()
            samples.append({"device_ms_six_steps": begin.elapsed_time(finish),
                            "sync_wall_ms_six_steps": (time.perf_counter() - wall) * 1000})
        return {"samples": samples,
                "median_device_ms_six_steps": statistics.median(v["device_ms_six_steps"] for v in samples),
                "median_sync_wall_ms_six_steps": statistics.median(v["sync_wall_ms_six_steps"] for v in samples)}

    # Balanced within-process order; process replications are a separate experiment.
    timings = [{"arm": arm, **measure(dynamic if arm == "dynamic" else lookup)}
               for arm in ("dynamic", "lookup", "lookup", "dynamic")]
    before_release = memory()
    del weight, bias
    gc.collect()
    after_release = memory()
    torch.npu.empty_cache()
    after_empty_cache = memory()
    print(json.dumps({"scope": "synthetic_single_projection_component_only",
                      "versions": {"torch": torch.__version__, "torch_npu": torch_npu.__version__},
                      "shape": {"steps": 6, "input": dim, "output": out_dim,
                                "hidden": hidden, "modalities": modalities, "expand": expand},
                      "dtype": "bfloat16", "same_batch_repeat_bit_equal": same_batch,
                      "rows": rows, "all_single_row_bit_equal": all(r["bit_equal"] for r in rows),
                      "rejected_off_catalog": rejected, "precompute_device_ms": precompute_ms,
                      "memory_bytes": {"initial": initial, "dynamic_live": dynamic_live,
                                       "setup_live": setup_live, "before_release": before_release,
                                       "after_release": after_release, "after_empty_cache": after_empty_cache},
                      "theoretical_weight_bias_bytes": (out_dim * dim + out_dim) * 2,
                      "theoretical_table_bytes": 6 * out_dim * 2, "timings": timings}, indent=2))


if __name__ == "__main__":
    main()
