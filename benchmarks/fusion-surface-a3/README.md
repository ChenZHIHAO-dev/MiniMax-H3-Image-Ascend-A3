# A3 collective fusion surface

Two real HCCL ranks on Ascend A3 9382, torch 2.10.0+cpu + torch-npu 2.10.0.post7, CANN 9.2.1. The `+cpu` torch build tag is the installed host package; actual measured operators run on NPU through torch-npu. Both ranks verify stream limits, use independent seeded BF16 inputs, and share unchanged inputs across each comparison. Matrix K5376/N14336; row counts 512/2048/4096/8192/16640; stream limits 24/48 and 20/40. These are two resource settings on one physical SKU.

## Exact AllReduce availability

The separate matmul + SUM AllReduce baseline completed all 10 shape/resource cells with 200 rank samples: [results](allreduce-baseline.json), [samples](allreduce-baseline-samples.csv). Exact fused `npu_mm_all_reduce_base` failed its S512 smoke on both ranks with `161001` / `EZ1009`: the installed `MatmulAllReduce_16` binary/configuration did not verify SoC `ascend910_93`. [Capability record](allreduce-capability.json) preserves the tested stack and sanitized diagnostics. There is no matched fused AllReduce timing curve on this stack.

## Separate B2: matched ReduceScatter

Both arms return the rank's contiguous half rows of SUM_rank(A_rank @ B_rank). Baseline is BF16 matmul followed by SUM ReduceScatter; fusion is the real `npu_mm_reduce_scatter_base` API. This changes output shape and communication volume relative to AllReduce and is analyzed separately. All 10 cells completed with 400 rank samples and FP32 selected-coordinate reference checks: [results](mc2-rs-main.json), [samples](mc2-rs-main-samples.csv).

| AIC/AIV stream limit | Rows S | Separate, ms | Fused, ms | Time reduction |
|---|---:|---:|---:|---:|
| 24/48 | 512 | 0.53610 | 0.78172 | -45.82% |
| 24/48 | 2048 | 1.41827 | 1.68589 | -18.87% |
| 24/48 | 4096 | 2.72124 | 2.85999 | -5.10% |
| 24/48 | 8192 | 5.26104 | 5.29304 | -0.61% |
| 24/48 | 16640 | 11.53087 | 10.52380 | +8.73% |
| 20/40 | 512 | 0.58633 | 0.75328 | -28.47% |
| 20/40 | 2048 | 1.61015 | 1.80388 | -12.03% |
| 20/40 | 4096 | 3.09379 | 3.19235 | -3.19% |
| 20/40 | 8192 | 6.04355 | 5.85093 | +3.19% |
| 20/40 | 16640 | 13.02533 | 11.72031 | +10.02% |

Each value is the median of the slower rank's Event duration for each matched collective call. Five blocks alternate ABBA/BAAB, producing 10 calls per arm per cell; two warmups are excluded. Synchronization barriers are outside timed regions. [Surface CSV](surface.csv) also preserves synchronized completion-wall medians, with 30 total arm-summary rows (10 AllReduce baseline, 20 matched ReduceScatter).

The first positive tested ReduceScatter point occurs at S16640 for 24/48, versus S8192 for 20/40. Short S512 is slower under fusion in both settings. At 24/48 S8192, −0.61% is near zero and has no significance claim. These sampled points establish a workload-dependent choice boundary; they do not locate an exact crossover or prove a general best fusion policy. No full-model speedup is inferred.

Correctness compares a selected 4×16 output submatrix with FP32 matmul plus HCCL SUM, using project tolerances atol2.0/rtol0.04 for BF16. The reference samples selected coordinates rather than the entire matrix. Input lifetime and output semantics are fixed, while fusion may round intermediates differently.

## Reproduction and source identity

[Exact diagnostics runner](diagnostics_runner.py) SHA-256 `b3592cbe3922edae3eb19433f27c770b3b6e41a1d8d1a640e72d66eab0e93d38` produced the baseline and B2. [Exact failed AllReduce harness](allreduce_runner.py) SHA-256 `537043e0965b514d245b881672737c537a0c3fa4a8099b7c2d1fa24211f97fff` binds the availability test. The current [lab CLI](../../labs/fusion_surface/README.md) adapts these into one entry with shared measurement helpers and explicit collective selection.

Transferred evidence archive SHA-256 was `f8f2a33539f42e3213ce653aa15251c45975611d85b9da8210168459a33447a6`, verified before reconstructing the sanitized public files. The archive and private environment paths are excluded. [File hashes](sha256.json) bind the public snapshots.
