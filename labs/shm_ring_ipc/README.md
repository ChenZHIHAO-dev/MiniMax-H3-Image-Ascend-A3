# Reused shared-memory slot IPC

A producer and consumer exchange one payload through one shared-memory slot. Every arm performs the same two copies: source bytes to shared memory, shared memory to a preallocated consumer buffer. The test compares fresh mappings, reused mappings with first touch inside the measured window, and reused pre-faulted mappings. It checks three payload bytes per exchange; it is not a full-payload digest test or a multi-slot queue implementation.

Linux host command from repository root:

```bash
python -m labs.shm_ring_ipc.shm_ring_bench --payload-mib 48 --samples 30 --blocks 2 --output local/runs/shm-001
```

`payload-mib` is slot capacity, `samples` is repetitions per arm per block, and `blocks` alternates order. The runner checks `/dev/shm` capacity before creating the slot. Process creation and source/destination allocation are excluded from every arm. Fresh inclusive time includes create/map/unlink orchestration; producer roundtrip excludes those operations. Reused prefault setup is reported separately. Inspect first-touch samples separately from warmed reuse.

[A3-host 48 MiB measurements](../../benchmarks/shm-ring-a3/README.md) retain raw samples and explain the setup/steady-state tradeoff. Linux tmpfs major-fault counters do not establish disk I/O. CPU tests of this probe establish IPC behavior, not NPU transfer or model generation speed.
