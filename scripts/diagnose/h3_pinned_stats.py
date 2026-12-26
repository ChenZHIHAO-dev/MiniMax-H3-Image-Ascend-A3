"""Opt-in, read-only host pinned-pool counters; no cache or memory changes."""
import importlib
import json
import os
from pathlib import Path

_KEYS = ("allocated_bytes.current", "active_bytes.current", "allocated_bytes.peak",
         "active_bytes.peak", "num_host_alloc", "num_host_free")


def diagnose(rank=0, stage="loaded", npu_module=None):
    if os.environ.get("H3_PIN_STATS", "0") != "1":
        return None
    report = {"event": "H3_PIN_STATS", "rank": rank, "stage": stage, "stats": {}}
    try:
        module = npu_module if npu_module is not None else importlib.import_module("torch_npu")
        stats = module.npu.memory.host_memory_stats()
        report["stats"] = {key: stats.get(key) for key in _KEYS}
        report["missing"] = [key for key in _KEYS if key not in stats]
    except Exception as error:
        report["stats_error"] = f"{type(error).__name__}: {error}"
    try:
        rows = Path("/proc/self/status").read_text().splitlines()
        fields = next(row.split() for row in rows if row.startswith("RssAnon:"))
        if len(fields) != 3 or fields[2] != "kB" or int(fields[1]) < 0:
            raise ValueError("unexpected RssAnon format")
        report["rss_anon_bytes"] = int(fields[1]) * 1024
    except Exception as error:
        report["rss_error"] = f"{type(error).__name__}: {error}"
    print(json.dumps(report, ensure_ascii=True), flush=True)
    return report
