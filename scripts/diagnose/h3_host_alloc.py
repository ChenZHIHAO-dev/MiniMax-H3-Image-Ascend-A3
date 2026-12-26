"""Opt-in host allocator observation; purge only this process's unused pages."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

_GIB = 1024 ** 3
_PURGE_ATTEMPTED = False
_STATS = ("allocated", "active", "resident", "retained")


def _load_api():
    # Resolve the allocator already loaded in this process. Never load another.
    api = ctypes.CDLL(None).mallctl
    api.argtypes = [ctypes.c_char_p, ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p,
                    ctypes.c_size_t]
    api.restype = ctypes.c_int
    return api


def _checked(api, name, old, old_size, new=None, new_size=0):
    code = api(name.encode("ascii"), old, old_size, new, new_size)
    if code != 0:
        raise RuntimeError(f"mallctl {name} returned {code}")


def _read_stats(api):
    epoch = ctypes.c_uint64(1)
    _checked(api, "epoch", None, None, ctypes.byref(epoch), ctypes.sizeof(epoch))
    result = {}
    for name in _STATS:
        value = ctypes.c_size_t()
        length = ctypes.c_size_t(ctypes.sizeof(value))
        _checked(api, f"stats.{name}", ctypes.byref(value), ctypes.byref(length))
        if length.value != ctypes.sizeof(value):
            raise RuntimeError(f"unexpected size for stats.{name}: {length.value}")
        result[name] = value.value
    return result


def _rss_anon():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("RssAnon:"):
            fields = line.split()
            if len(fields) != 3 or fields[2] != "kB":
                raise RuntimeError("unexpected RssAnon format")
            value = int(fields[1])
            if value < 0:
                raise RuntimeError("negative RssAnon")
            return value * 1024
    raise RuntimeError("RssAnon missing")


def _snapshot(api):
    return {"stats": _read_stats(api), "rss_anon_bytes": _rss_anon()}


def diagnose(rank=0, stage="loaded"):
    """Log byte counts. Off by default; never fail model loading on an error.

    H3_HOST_ALLOC=stats refreshes allocator counters and reads /proc/self/status.
    H3_HOST_ALLOC=purge also attempts one arena purge when both guards pass.
    Refreshing the jemalloc epoch does not change allocation/decay settings.
    """
    global _PURGE_ATTEMPTED
    mode = os.environ.get("H3_HOST_ALLOC", "0")
    if mode in ("0", "", "off"):
        return None
    report = {"rank": rank, "stage": stage, "mode": mode, "unit": "bytes"}
    try:
        if mode not in ("stats", "purge"):
            raise ValueError("H3_HOST_ALLOC must be stats or purge")
        api = _load_api()
        before = report["before"] = _snapshot(api)
        stats = before["stats"]
        eligible = (before["rss_anon_bytes"] > 12 * _GIB
                    and stats["resident"] - stats["active"] >= 4 * _GIB)
        if mode == "stats":
            report["action"] = "stats_only"
        elif _PURGE_ATTEMPTED:
            report["action"] = "already_attempted"
        elif not eligible:
            report["action"] = "guards_not_met"
        else:
            # Mark before calling: even a failed purge is never retried.
            _PURGE_ATTEMPTED = True
            report["action"] = "purge_attempted"
            _checked(api, "arena.4096.purge", None, None)
            report["action"] = "purged"
            report["after"] = _snapshot(api)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        report.setdefault("action", "unavailable")
    print("H3_HOST_ALLOC " + json.dumps(report, ensure_ascii=True), flush=True)
    return report
