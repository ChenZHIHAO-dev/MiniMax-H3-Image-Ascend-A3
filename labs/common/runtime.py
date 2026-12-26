"""Explicit device selection, synchronized timing, and portable result files."""
from __future__ import annotations

import csv
import importlib
import json
import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping


@dataclass(frozen=True)
class DeviceContext:
    name: str
    device: str
    torch: Any = None
    backend: Any = None

    def synchronize(self) -> None:
        if self.backend is not None:
            self.backend.synchronize()

    def measure(self, fn: Callable[[], Any], iterations: int = 1) -> dict[str, Any]:
        """One synchronized region; device events never stand in for wall time."""
        if iterations < 1:
            raise ValueError("iterations must be positive")
        self.synchronize()
        begin = end = None
        if self.backend is not None:
            begin = self.backend.Event(enable_timing=True)
            end = self.backend.Event(enable_timing=True)
        wall = time.perf_counter()
        if begin is not None:
            begin.record()
        for _ in range(iterations):
            fn()
        if end is not None:
            end.record()
        self.synchronize()
        return {
            "wall_ms": (time.perf_counter() - wall) * 1000 / iterations,
            "device_ms": begin.elapsed_time(end) / iterations if begin else None,
            "timer": "device_event_and_synchronized_wall" if begin else "cpu_wall",
        }

    def time_ms(self, fn: Callable[[], Any], iterations: int = 1) -> float:
        return self.measure(fn, iterations)["wall_ms"]

    def telemetry(self) -> dict[str, Any]:
        """Allocator bytes are not physical HBM usage. Power is never fabricated."""
        self.synchronize()
        memory = None
        if self.backend is not None:
            memory = {key: int(getattr(self.backend, method)()) for key, method in (
                ("allocated", "memory_allocated"), ("reserved", "memory_reserved"),
                ("peak_allocated", "max_memory_allocated"))}
        return {"memory_bytes": memory,
                "memory_status": "allocator" if memory is not None else "unsupported",
                "power_w": None, "power_status": "unsupported_requires_vendor_sampler"}


def select_device(name: str = "auto") -> DeviceContext:
    """Explicit unavailable targets fail. Auto records the selected device."""
    if name not in ("auto", "cpu", "cuda", "npu"):
        raise ValueError(f"unsupported device: {name}")
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        if name in ("auto", "cpu"):
            return DeviceContext("cpu", "cpu")
        raise RuntimeError(f"{name} requested but torch is unavailable") from None
    if name in ("auto", "npu"):
        try:
            importlib.import_module("torch_npu")
        except ImportError:
            if name == "npu":
                raise RuntimeError("npu requested but torch_npu is unavailable") from None
        npu = getattr(torch, "npu", None)
        if npu is not None and npu.is_available():
            npu.set_device(0)
            return DeviceContext("npu", "npu:0", torch, npu)
        if name == "npu":
            raise RuntimeError("npu requested but no NPU is available")
    if name in ("auto", "cuda") and torch.cuda.is_available():
        torch.cuda.set_device(0)
        return DeviceContext("cuda", "cuda:0", torch, torch.cuda)
    if name == "cuda":
        raise RuntimeError("cuda requested but no CUDA device is available")
    return DeviceContext("cpu", "cpu", torch)


def paired_order(rounds: int = 2) -> Iterable[tuple[int, str]]:
    """Alternate ABBA / BAAB blocks, preserving all individual samples."""
    if rounds < 1:
        raise ValueError("rounds must be positive")
    for block in range(rounds):
        for arm in ("ABBA" if block % 2 == 0 else "BAAB"):
            yield block, arm


def write_result_files(output_dir: str | Path, metadata: Mapping[str, Any],
                  rows: Iterable[Mapping[str, Any]]) -> None:
    """Persist a run owned by the caller, including progress checkpoints."""
    rows = list(rows)
    for row in rows:
        if any(isinstance(v, float) and not math.isfinite(v) for v in row.values()):
            raise ValueError("non-finite sample")
    encoded = json.dumps({"metadata": dict(metadata), "samples": rows}, indent=2,
                         allow_nan=False)
    output = Path(output_dir)
    if not output.is_dir():
        raise FileNotFoundError("result directory must already exist")
    (output / "results.json").write_text(encoded + "\n", encoding="utf-8")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_results(output_dir: str | Path, metadata: Mapping[str, Any],
                  rows: Iterable[Mapping[str, Any]]) -> None:
    """Create a new run directory; existing runs cannot be overwritten."""
    rows = list(rows)
    json.dumps({"metadata": dict(metadata), "samples": rows}, allow_nan=False)
    Path(output_dir).mkdir(parents=True, exist_ok=False)
    write_result_files(output_dir, metadata, rows)


def power_snapshot(backend: str, device_index: int = 0) -> dict[str, Any]:
    """Retain vendor sampler output; attribution/energy require separate analysis."""
    commands = {
        "npu": ["npu-smi", "info", "-t", "power", "-i", str(device_index)],
        "cuda": ["nvidia-smi", "-i", str(device_index), "--query-gpu=power.draw",
                 "--format=csv,noheader,nounits"],
    }
    if backend not in commands:
        return {"status": "unsupported", "backend": backend, "power_w": None}
    try:
        result = subprocess.run(commands[backend], capture_output=True, text=True, timeout=10)
        return {"status": "sampled" if result.returncode == 0 else "vendor_error",
                "returncode": result.returncode, "stdout": result.stdout,
                "stderr": result.stderr, "backend": backend,
                "scope": "raw_vendor_reading_attribution_unverified"}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "unavailable", "backend": backend, "error": str(exc)}
