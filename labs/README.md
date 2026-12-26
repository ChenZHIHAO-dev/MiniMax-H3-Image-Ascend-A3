# Component labs

These experiments are separate from the frozen A3 service. They use synthetic tensors or buffers and require no model checkpoint. CPU tests establish portable correctness; device evidence names the actual backend. `--device auto` selects NPU, CUDA, then CPU and records the selection. An explicit unavailable target fails. The NPU-only power/fusion probes require torch-npu and supported vendor APIs and do not substitute CPU results.

| Lab | Question | Runtime and evidence |
|---|---|---|
| [AdaLN folding](adaln_folding/README.md) | What does a fixed projection catalog save, and when is lookup valid? | CPU/CUDA/NPU; [measured A3 component](../benchmarks/adaln-a3-synthetic/README.md) |
| [Power and co-load](power_phase/README.md) | How do paired Die workloads and start offsets affect overlap and power? | Two NPU processes; [12 measured A3 runs](../benchmarks/power-coload-a3/README.md) |
| [Fusion surface](fusion_surface/README.md) | Which sequence/resource shapes favor attention or compute/communication paths? | NPU two-rank [measured collective surface](../benchmarks/fusion-surface-a3/README.md) |
| [Shared-memory IPC](shm_ring_ipc/README.md) | Where does mapping and first-touch time go when a shared slot is reused? | Linux CPU, two spawned processes; [48 MiB A3-host result](../benchmarks/shm-ring-a3/README.md) |

From the repository root, install CPU PyTorch and run:

```bash
python -m unittest discover -s labs/tests -v
```

```bash
python -m labs.validate_public
```

Each CLI takes a new output directory. Use `local/runs/` or `.local-lab-runs/` for private runs; curated `benchmarks/` evidence is checked in deliberately. Retain all individual samples, version and shape metadata, requested/selected backend, first-use cost, synchronized wall time and device Event time where supported. CPU wall time is never labeled device Event time. A lookup view can launch no compute kernel, so its Event duration includes queue/timer overhead.

[common](common/runtime.py) supplies typed device context, timing, allocator counters, alternating ABBA/BAAB order and no-overwrite JSON/CSV output. Unsupported power telemetry is explicit; the NPU co-load probes use a separate vendor sampler and retain its raw observations. Device runners keep their process and synchronization contracts while using the common measurement providers. Exact measured snapshots remain with each benchmark; later adapters do not alter their provenance.
