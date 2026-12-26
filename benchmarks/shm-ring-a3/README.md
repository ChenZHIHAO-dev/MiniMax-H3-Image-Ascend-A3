# A3 host shared-memory IPC, 48 MiB

Measured on the actual A3 host, Linux CPU path, with 16 GiB `/dev/shm`. One slot, two spawned processes, two copies in every arm, 30 samples per arm and two order blocks: 180/180 payload checks passed. [JSON](results.json) and [CSV](samples.csv) preserve the individual measurements; [exact runner](runner.py) records the experiment as executed.

Median orchestrated sample time was 42.1317 ms for a fresh mapping and 9.2179 ms for reused pre-faulted memory. Reused memory without prefault took about 32.6 ms on first touch, then 9.2492 ms at steady state. Prefault setup took about 25.2 ms: it moves first-touch work before serving rather than eliminating it. Fresh producer roundtrip median was 30.8675 ms, which excludes fresh mapping/unlink orchestration.

Fresh samples reported median 793 minor and 12,288 major faults, versus warmed reuse 25 minor and zero major faults. These are process counters on tmpfs; major-fault categorization does not prove disk I/O. Process startup, allocation and destination prefault were excluded from all samples. The runner checks three payload bytes, not a full-buffer digest; the measured benefit concerns mapping/reuse and page-touch costs, not a zero-copy claim.

Re-run with a new directory using the [lab command](../../labs/shm_ring_ipc/README.md). This component is separate from PNG encoding, NPU D2H and model inference. Original runner SHA-256: `2ca701ecbfbf497d298838f78a25f8aabc6a60f36c532c70b63d4821c00e680b`.
