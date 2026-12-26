# Fixed-catalog AdaLN projection

The synthetic input is a catalog of post-SiLU time embeddings. A BF16/FP32 linear projection produces `[T, modality, expand, hidden]`, then materializes `[T, expand, modality, hidden]`. The dynamic arm projects one row per step; the folded arm indexes the precomputed table. Off-catalog IDs fail. Random embeddings are not the real scheduler timesteps, and checkpoint/time-embedder/DP/SP/image quality are outside this component.

Small portable run, from repository root:

```bash
python -m labs.adaln_folding --device cpu --output local/runs/adaln-cpu-001
```

H3-sized A3-shaped synthetic run (about 500 MiB projection parameters):

```bash
python -m labs.adaln_folding --device npu --dtype bfloat16 --hidden 5376 --dim 2688 --modalities 3 --expand 6 --steps 6 --warmup 6 --samples 24 --blocks 2 --output local/runs/adaln-npu-001
```

`hidden`, `dim`, `modalities`, `expand` define projection output width; `steps` defines the legal catalog. `blocks` alternates ABBA and BAAB, `samples` records repeats within each arm, and `warmup` is excluded. Outputs include bitwise equality and max-absolute error for every row, table bytes, allocator snapshots, precompute first-use time and each timed sample. Batched versus single-row matmul may use different reduction algorithms on another backend: inspect the recorded error instead of assuming exact equality.

[Historical A3 evidence](../../benchmarks/adaln-a3-synthetic/README.md) used the exact archived runner, one ABBA sequence and 24 samples per arm block. The portable CLI adds backend selection, smaller defaults and alternating rounds. It does not replace that provenance.
