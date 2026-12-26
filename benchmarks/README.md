# Curated component measurements

| Evidence | Actual target | Scope |
|---|---|---|
| [AdaLN projection](adaln-a3-synthetic/README.md) | Ascend A3 9382, torch/torch-npu 2.10 | Synthetic BF16 six-row projection/table; no checkpoint or image quality |
| [Native sustained co-load](power-coload-a3/README.md) | Ascend A3 9382, two Die | Six synthetic cases, two repeats; raw power channels un-attributed |
| [Collective fusion surface](fusion-surface-a3/README.md) | Ascend A3 9382, two HCCL ranks | Exact AllReduce unavailable; separate matched ReduceScatter in 10 cells |
| [Shared-memory IPC](shm-ring-a3/README.md) | Linux CPU on A3 host | 48 MiB, two spawned workers, one shared slot, 180 checks |

Small JSON/CSV files preserve measured samples and exact source runners. Portable adaptations live in [labs](../labs/README.md). Each result keeps its own shape, runtime and timing boundaries. Full-model results remain in [evidence](../evidence/symmetric-profiles/symmetric-profile-results.json); component savings are not added to the end-to-end score.
