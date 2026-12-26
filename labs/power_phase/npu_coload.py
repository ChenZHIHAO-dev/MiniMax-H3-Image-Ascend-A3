"""Synthetic native LaserAttention/GEMM co-load; independent processes, Ascend NPU only."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import threading
import time
import traceback
from typing import Any
from multiprocessing.connection import Connection
from labs.common import DeviceContext, power_snapshot, write_result_files


def execute_worker(queue: Any, commands: Connection, spec: dict[str, Any],
                   args: argparse.Namespace) -> None:
    try:
        import torch
        import torch_npu
        import mindiesd  # noqa: F401 - registers vendor operators
        torch.npu.set_device(spec["device"])
        stream = torch.npu.current_stream()
        torch.npu.set_stream_limit(stream, args.cube, args.vector)
        limits = torch.npu.get_stream_limit(stream)
        if limits["cube_core_num"] != args.cube or limits["vector_core_num"] != args.vector:
            raise RuntimeError(f"Stream limits mismatch: {limits}")
        torch.manual_seed(20261205 + spec["device"])
        device = f'npu:{spec["device"]}'
        if spec["kind"] == "attention":
            shape = (1, args.heads, args.sequence, args.dimension)
            q = torch.randn(shape, device=device, dtype=torch.bfloat16)
            k = torch.randn_like(q)
            # Required native launch signature uses FP16 V, Q/K remain BF16.
            v = torch.randn(shape, device=device, dtype=torch.float16)

            def operation() -> Any:
                result = torch.ops.mindiesd.la(q, k, v, None, None, None,
                    args.dimension ** -0.5, args.heads, 'BNSD', 1.0, 2147483647, 1, True)
                return result[-1]
        else:
            a = torch.randn((args.m, args.k), device=device, dtype=torch.bfloat16)
            b = torch.randn((args.k, args.n), device=device, dtype=torch.bfloat16)

            def operation() -> Any:
                return torch.mm(a, b)
        for _ in range(args.warmup):
            output = operation()
        torch.npu.synchronize()
        if not bool(torch.isfinite(output).all().cpu()):
            raise RuntimeError("Nonfinite native output")
        correctness = {"finite": True}
        if spec["kind"] == "attention":
            positions = [0, args.sequence // 2, args.sequence - 1]
            qc = q[:, :, positions, :].float().cpu()
            kc, vc = k.float().cpu(), v.float().cpu()
            reference = torch.softmax(torch.matmul(qc, kc.transpose(-1, -2)) * args.dimension ** -0.5, dim=-1) @ vc
            actual = output[:, :, positions, :].float().cpu()
            max_abs = float((actual - reference).abs().max())
            rms = float((actual - reference).square().mean().sqrt())
            correctness.update(max_abs_error=max_abs, rms_error=rms, checked_query_positions=positions)
            if not torch.allclose(actual, reference, atol=0.03, rtol=0.03):
                raise RuntimeError(f"Attention reference mismatch {correctness}")
        else:
            reference = a[:4].float().cpu() @ b[:, :16].float().cpu()
            actual = output[:4, :16].float().cpu()
            max_abs = float((actual - reference).abs().max())
            correctness.update(max_abs_error=max_abs, checked_submatrix=[4, 16])
            if not torch.allclose(actual, reference, atol=2.0, rtol=0.03):
                raise RuntimeError(f"GEMM reference mismatch {correctness}")
        queue.put({"status": "ready", "spec": spec, "limits": limits,
                   "correctness": correctness, "torch": torch.__version__,
                   "torch_npu": torch_npu.__version__})
        launch = commands.recv()
        target = launch + spec.get("offset", 0)
        while time.monotonic() < target:
            time.sleep(max(0, min(0.002, target - time.monotonic())))
        begin = time.monotonic()
        samples = []
        while time.monotonic() - begin < args.seconds:
            context = DeviceContext("npu", device, torch, torch.npu)
            measured = context.measure(operation)
            samples.append(float(measured["device_ms"]))
        finish = time.monotonic()
        queue.put({"status": "done", "spec": spec, "begin_monotonic": begin,
                   "end_monotonic": finish, "duration_s": finish - begin,
                   "event_ms": samples, "iterations": len(samples),
                   "iterations_per_s": len(samples) / (finish - begin)})
    except BaseException:
        queue.put({"status": "error", "spec": spec, "traceback": traceback.format_exc()})


def telemetry(stop: threading.Event, rows: list[dict[str, Any]], npu_id: int,
              interval: float) -> None:
    while not stop.is_set():
        t = time.monotonic()
        rows.append({"monotonic_s": t, **power_snapshot("npu", npu_id)})
        stop.wait(interval)


def run_case(name: str, specs: list[dict[str, Any]],
             args: argparse.Namespace) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    processes, controls = [], []
    reports, power = [], []
    for spec in specs:
        parent, child = ctx.Pipe()
        processes.append(ctx.Process(target=execute_worker, args=(queue, child, spec, args)))
        controls.append(parent)
    stop = threading.Event()
    monitor = None
    try:
        for process in processes:
            process.start()
        for _ in processes:
            report = queue.get(timeout=args.timeout)
            reports.append(report)
            if report["status"] != "ready":
                raise RuntimeError(report.get("traceback", str(report)))
        monitor = threading.Thread(target=telemetry, args=(stop, power, args.npu_id, args.telemetry_interval))
        monitor.start()
        launch = time.monotonic() + 1.0
        for control in controls:
            control.send(launch)
        for _ in processes:
            report = queue.get(timeout=args.timeout)
            reports.append(report)
            if report["status"] != "done":
                raise RuntimeError(report.get("traceback", str(report)))
        return {"name": name, "status": "measured", "launch_monotonic": launch,
                "reports": reports, "power_raw": power}
    finally:
        stop.set()
        if monitor is not None:
            monitor.join(timeout=15)
        for process in processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join()


def main(args: argparse.Namespace) -> None:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    def spec(kind: str, device: int, offset: float = 0) -> dict[str, Any]:
        return dict(kind=kind, device=device, offset=offset)
    cases = {
        "solo_attention_0": [spec("attention", 0)],
        "solo_attention_1": [spec("attention", 1)],
        "solo_gemm_1": [spec("gemm", 1)],
        "dual_attention": [spec("attention", 0), spec("attention", 1)],
        "cross_attention_gemm": [spec("attention", 0), spec("gemm", 1)],
        "offset_attention_gemm": [spec("attention", 0), spec("gemm", 1, args.offset)],
    }
    results = []
    for repeat in range(args.repeats):
        selected = args.cases.split(",") if args.cases else list(cases)
        if repeat % 2:
            selected.reverse()
        for name in selected:
            try:
                result = run_case(name, cases[name], args)
            except Exception:
                result = {"name": name, "status": "failed", "traceback": traceback.format_exc()}
            result["repeat"] = repeat
            results.append(result)
            (output / "results.json").write_text(json.dumps({"config": vars(args),
                "power_scope": "Raw npu-smi card/chip readings retained; attribution unverified, do not sum duplicate readings.",
                "interpretation": "Heterogeneous co-load is a proxy, not an actual model phase-stagger experiment; offset control changes overlap.",
                "native_dtype": "Q/K BF16, V FP16 required by verified native launch; GEMM BF16",
                "results": results}, indent=2))
            print(json.dumps({"case": name, "repeat": repeat, "status": result["status"]}), flush=True)
    rows = [{"case": result["name"], "repeat": result["repeat"],
             "device": report["spec"]["device"], "kind": report["spec"]["kind"],
             "iteration": i, "event_ms": value}
            for result in results for report in result.get("reports", [])
            for i, value in enumerate(report.get("event_ms", []))]
    write_result_files(output, {"config": vars(args), "results": results}, rows)
    if any(result["status"] != "measured" for result in results):
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sequence", type=int, default=16640)
    parser.add_argument("--heads", type=int, default=28)
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument("--m", type=int, default=16640)
    parser.add_argument("--k", type=int, default=5376)
    parser.add_argument("--n", type=int, default=14336)
    parser.add_argument("--cube", type=int, default=24)
    parser.add_argument("--vector", type=int, default=48)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--offset", type=float, default=1.0)
    parser.add_argument("--npu-id", type=int, default=6)
    parser.add_argument("--telemetry-interval", type=float, default=0.5)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--cases", default="")
    main(parser.parse_args())
