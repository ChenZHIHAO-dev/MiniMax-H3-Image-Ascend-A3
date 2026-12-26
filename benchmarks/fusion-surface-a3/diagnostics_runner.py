"""Separate B2 reduce-scatter diagnostic or baseline-only AllReduce scan."""
import argparse
import csv
from datetime import timedelta
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback


def worker(rank, args):
    import torch
    import torch_npu
    import torch.distributed as dist
    torch.npu.set_device(rank)
    device = torch.device(f"npu:{rank}")
    rows, statuses = [], []
    initialized = False
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(args.port),
                          RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank))
        dist.init_process_group("hccl", rank=rank, world_size=2, timeout=timedelta(seconds=args.timeout))
        initialized = True
        group = dist.distributed_c10d._get_default_group()
        arms = ("standalone",) if args.baseline_only else ("standalone", "mc2")
        try:
            backend = group._get_backend(device)
            hcom = backend.get_hccl_comm_name(rank)
            fused_api = None if args.baseline_only else (torch_npu.npu_mm_all_reduce_base if args.collective == "allreduce" else torch_npu.npu_mm_reduce_scatter_base)
            if not isinstance(hcom, str) or not hcom:
                raise RuntimeError("HCCL communicator name missing")
        except Exception:
            statuses.append({"component": "MC2", "status": "unavailable", "traceback": traceback.format_exc()})
            return
        for cube, vector in [(24, 48), (20, 40)]:
            streams = {arm: torch.npu.Stream(device=device) for arm in arms}
            for arm, stream in streams.items():
                torch.npu.set_stream_limit(stream, cube, vector)
                limit = torch.npu.get_stream_limit(stream)
                if limit["cube_core_num"] != cube or limit["vector_core_num"] != vector:
                    raise RuntimeError(f"Rank {rank} {arm} stream limit mismatch: {limit}")
                statuses.append({"component": "stream", "rank": rank, "arm": arm,
                                 "cube": cube, "vector": vector, "readback": limit, "status": "verified"})
            for sequence in args.sequences:
                torch.manual_seed(20261205 + rank * 101 + sequence)
                a = torch.randn((sequence, args.k), device=device, dtype=torch.bfloat16)
                b = torch.randn((args.k, args.n), device=device, dtype=torch.bfloat16)

                def standalone():
                    output = torch.mm(a, b)
                    if args.collective == "allreduce":
                        dist.all_reduce(output, op=dist.ReduceOp.SUM)
                        return output
                    result = torch.empty((sequence // 2, args.n), device=device, dtype=output.dtype)
                    dist.reduce_scatter_tensor(result, output, op=dist.ReduceOp.SUM)
                    return result

                def fused():
                    if args.collective == "allreduce":
                        return fused_api(a, b, hcom, reduce_op="sum")
                    return fused_api(a, b, hcom, 2, reduce_op="sum")

                operations = {"standalone": standalone, "mc2": fused}
                if args.collective == "allreduce":
                    reference = a[:4].float() @ b[:, :16].float()
                    dist.all_reduce(reference)
                else:
                    selected = torch.cat((a[:4], a[sequence // 2:sequence // 2 + 4]), dim=0)
                    reference = selected.float() @ b[:, :16].float()
                    dist.all_reduce(reference)
                    reference = reference[rank * 4:rank * 4 + 4]
                reference = reference.cpu()
                for stream in streams.values():
                    stream.wait_stream(torch.npu.current_stream())
                for arm in arms:
                    with torch.npu.stream(streams[arm]):
                        for _ in range(args.warmup):
                            output = operations[arm]()
                    streams[arm].synchronize()
                    actual = output[:4, :16].float().cpu()
                    error = float((actual - reference).abs().max())
                    if not torch.allclose(actual, reference, atol=args.atol, rtol=args.rtol):
                        raise RuntimeError(f"Rank {rank} {arm} S={sequence} reference error {error}")
                    statuses.append({"component": arm, "sequence": sequence, "cube": cube,
                                     "vector": vector, "rank": rank, "status": "correct",
                                     "max_abs_error": error, "dtype": str(output.dtype),
                                     "reference": "FP32 matmul selected4x16 then HCCL SUM; finite tolerance BF16 rounding"})
                for block in range(args.blocks):
                    # All ranks must choose the identical collective order.
                    order = ["standalone", "mc2", "mc2", "standalone"]
                    if block % 2:
                        order = ["mc2", "standalone", "standalone", "mc2"]
                    if args.baseline_only:
                        order = ["standalone", "standalone"]
                    for order_index, arm in enumerate(order):
                        dist.barrier()
                        stream = streams[arm]
                        begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                        wall = time.perf_counter_ns()
                        with torch.npu.stream(stream):
                            begin.record()
                            output = operations[arm]()
                            end.record()
                        end.synchronize()
                        wall_ms = (time.perf_counter_ns() - wall) / 1e6
                        rows.append({"rank": rank, "sequence": sequence, "k": args.k, "n": args.n,
                                     "cube": cube, "vector": vector, "arm": arm, "block": block,
                                     "order_index": order_index, "event_ms": float(begin.elapsed_time(end)),
                                     "wall_ms": wall_ms, "dtype": str(output.dtype)})
                del a, b, output
                torch.npu.empty_cache()
        statuses.append({"component": "scan", "status": "completed"})
    except BaseException:
        statuses.append({"component": "scan", "status": "failed", "traceback": traceback.format_exc()})
    finally:
        path = Path(args.output) / f"rank{rank}.json"
        path.write_text(json.dumps({"rank": rank, "torch": torch.__version__,
            "torch_npu": torch_npu.__version__, "statuses": statuses, "samples": rows}, indent=2))
        if initialized:
            dist.destroy_process_group()


def main(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=worker, args=(rank, args)) for rank in (0, 1)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=args.total_timeout)
    for process in processes:
        if process.is_alive():
            process.terminate()
            process.join()
    ranks = []
    for rank in (0, 1):
        path = output / f"rank{rank}.json"
        ranks.append(json.loads(path.read_text()) if path.exists() else
                     {"rank": rank, "statuses": [{"component": "scan", "status": "missing_rank_result"}], "samples": []})
    complete = all(any(s.get("component") == "scan" and s.get("status") == "completed"
                       for s in result["statuses"]) for result in ranks)
    summary = {"config": vars(args), "status": "completed" if complete else "incomplete",
               "semantics": "AllReduce returns complete SUM_rank(A_rank@B_rank); ReduceScatter returns rank contiguous half rows of the same sum. B2 is separate from exact AllReduce experiment; intermediate BF16 rounding may differ.",
               "timing": "Per-rank current-arm stream events and wall time through end.synchronize; rank barrier excluded; report slower rank for collective completion.",
               "ranks": ranks}
    (output / "results.json").write_text(json.dumps(summary, indent=2))
    rows = [sample for rank in ranks for sample in rank["samples"]]
    if rows:
        with (output / "samples.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"output": str(output), "status": summary["status"], "samples": len(rows)}))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--collective", choices=["allreduce", "reduce_scatter"], default="reduce_scatter")
    parser.add_argument("--sequences", type=int, nargs="+", default=[512, 2048, 4096, 8192, 16640])
    parser.add_argument("--k", type=int, default=5376)
    parser.add_argument("--n", type=int, default=14336)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--port", type=int, default=29671)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--total-timeout", type=int, default=1800)
    parser.add_argument("--atol", type=float, default=2.0)
    parser.add_argument("--rtol", type=float, default=0.04)
    main(parser.parse_args())
