"""Linux SPSC single-slot shared-memory copy experiment; Python 3.12 stdlib only."""
import argparse
import csv
import json
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import platform
import resource
import shutil
import time


def faults():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_minflt, r.ru_majflt


def worker(control, data, producer, size):
    source = bytes([37]) * size if producer else None
    destination = bytearray(size) if not producer else None
    if destination is not None:
        for offset in range(0, size, 4096):
            destination[offset] = 0
    slot = None
    control.send({"ready": True})
    try:
        while True:
            command = control.recv()
            op = command[0]
            if op == "stop":
                return
            if op == "map":
                before = faults()
                t = time.perf_counter_ns()
                slot = SharedMemory(name=command[1])
                control.send({"map_ns": time.perf_counter_ns() - t,
                              "map_minor": faults()[0] - before[0]})
            elif op == "prefault":
                before = faults()
                t = time.perf_counter_ns()
                for offset in range(0, size, 4096):
                    if producer:
                        slot.buf[offset] = 0
                    else:
                        _ = slot.buf[offset]
                control.send({"prefault_ns": time.perf_counter_ns() - t,
                              "prefault_minor": faults()[0] - before[0]})
            elif op == "close":
                slot.close()
                slot = None
                control.send({"closed": True})
            elif op == "run":
                before = faults()
                t = time.perf_counter_ns()
                if producer:
                    slot.buf[:size] = source
                    data.send(1)
                    data.recv()
                    valid = True
                else:
                    data.recv()
                    destination[:] = slot.buf[:size]
                    valid = all(destination[i] == 37 for i in (0, size // 2, size - 1))
                    data.send(1)
                elapsed = time.perf_counter_ns() - t
                after = faults()
                control.send({"elapsed_ns": elapsed, "minor_faults": after[0] - before[0],
                              "major_faults": after[1] - before[1], "valid": valid})
    finally:
        if slot is not None:
            slot.close()


def run(args):
    size = args.payload_mib * 1024 * 1024
    capacity = shutil.disk_usage("/dev/shm")
    if size <= 0 or size + 2 * 1024 * 1024 > capacity.free:
        raise RuntimeError(f"Payload {size} bytes exceeds safe /dev/shm free {capacity.free}; one slot plus 2 MiB reserve required")
    ctx = mp.get_context("spawn")
    p_control, pc = ctx.Pipe()
    c_control, cc = ctx.Pipe()
    pd, cd = ctx.Pipe()
    processes = [ctx.Process(target=worker, args=(pc, pd, True, size)),
                 ctx.Process(target=worker, args=(cc, cd, False, size))]
    for process in processes:
        process.start()
    controls = [p_control, c_control]
    for control in controls:
        control.recv()
    rows = []
    setup_rows = []
    slot = None
    try:
        # Alternating direction by block reduces fixed-order drift; every arm has same copies.
        for block in range(args.blocks):
            modes = ["fresh", "reused_unprefaulted", "reused_prefaulted"]
            if block % 2:
                modes.reverse()
            for mode in modes:
                setup_start = time.perf_counter_ns()
                if mode != "fresh":
                    slot = SharedMemory(create=True, size=size)
                    for control in controls:
                        control.send(("map", slot.name))
                    mapped = [control.recv() for control in controls]
                    prefault = []
                    if mode == "reused_prefaulted":
                        # Producer first allocates backing pages, then consumer faults its mapping.
                        for control in controls:
                            control.send(("prefault",))
                            prefault.append(control.recv())
                    setup_rows.append({"block": block, "mode": mode,
                                       "setup_ns": time.perf_counter_ns() - setup_start,
                                       "mapping": mapped, "prefault": prefault})
                for sample in range(args.samples):
                    inclusive_start = time.perf_counter_ns()
                    if mode == "fresh":
                        slot = SharedMemory(create=True, size=size)
                        for control in controls:
                            control.send(("map", slot.name))
                        mapped = [control.recv() for control in controls]
                    c_control.send(("run",))
                    p_control.send(("run",))
                    producer, consumer = p_control.recv(), c_control.recv()
                    if mode == "fresh":
                        for control in controls:
                            control.send(("close",))
                        for control in controls:
                            control.recv()
                        slot.close()
                        slot.unlink()
                        slot = None
                    inclusive_ns = time.perf_counter_ns() - inclusive_start
                    if not producer["valid"] or not consumer["valid"]:
                        raise RuntimeError("Payload validation failed")
                    row = {"block": block, "mode": mode, "sample": sample,
                           "payload_bytes": size, "copy_count": 2,
                           "producer_roundtrip_ns": producer["elapsed_ns"],
                           "orchestrated_sample_ns": inclusive_ns,
                           "producer_minor_faults": producer["minor_faults"],
                           "consumer_minor_faults": consumer["minor_faults"],
                           "producer_major_faults": producer["major_faults"],
                           "consumer_major_faults": consumer["major_faults"],
                           "valid": True}
                    rows.append(row)
                if slot is not None:
                    for control in controls:
                        control.send(("close",))
                    for control in controls:
                        control.recv()
                    slot.close()
                    slot.unlink()
                    slot = None
    finally:
        for control in controls:
            control.send(("stop",))
        for process in processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join()
        if slot is not None:
            slot.close()
            slot.unlink()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"platform": platform.platform(), "python": platform.python_version(),
                "shm_total_bytes": capacity.total, "shm_free_bytes_before": capacity.free,
                "slot_count": 1, "setup": setup_rows,
                "copy_policy": "producer bytes -> shm; shm -> preallocated consumer bytearray; three-byte validation inside roundtrip",
                "timing": "producer roundtrip excludes mapping/prefault; orchestrated_sample includes fresh mapping/unlink and IPC; reused setup separately reported",
                "notes": "reused_unprefaulted sample 0 is first touch; later samples are warm. Process launch/source/destination allocation and destination prefault excluded from all samples."}
    (output / "results.json").write_text(json.dumps({"metadata": metadata, "samples": rows}, indent=2))
    with (output / "samples.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"output": str(output), "samples": len(rows), "valid": True}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload-mib", type=int, default=16)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.samples < 1 or args.blocks < 1:
        parser.error("samples and blocks must be positive")
    run(args)
