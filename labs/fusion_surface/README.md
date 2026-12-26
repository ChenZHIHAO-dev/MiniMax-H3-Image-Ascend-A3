# Collective fusion surface

The two-rank MC2 scan compares separate BF16 matmul plus SUM AllReduce with the vendor fused matmul-all-reduce API on the same rank-local inputs. It retains synchronized Event/wall samples, tolerances and actual numerical errors. ABBA/BAAB changes order across blocks. Both ranks must complete; unsupported APIs, missing ranks or worker failures produce incomplete status and nonzero exit.

```bash
python -m labs.fusion_surface.npu_mc2_scan --output local/runs/mc2-001 --sequences 512 2048 4096 --blocks 5
```

`--k`/`--n` define matrix dimensions, `--sequences` sweeps rows, `--blocks` controls paired repeats, and `--port` is the local process-group rendezvous port. Default absolute/relative tolerances (2.0/0.04) are experiment parameters for BF16 and must be reviewed with recorded max error; they are not a quality guarantee. Collective completion uses the slower rank. Separate BF16 intermediates can round differently from fusion. This probe contains no service, scheduler or full-model quality test.

The measured A3 runtime could not launch its exact fused AllReduce kernel (`161001` / `EZ1009`, no matching `ascend910_93` MatmulAllReduce binary). That cell is a failure, not a timing result. `--baseline-only --collective allreduce` measures the separate reference path without fused lookup. A separately labeled B2 uses `--collective reduce_scatter`: it returns the rank's contiguous half of SUM rows, so its bytes and performance are a different collective. Compare B2 only against its own matmul+ReduceScatter baseline.

[Actual A3 results](../../benchmarks/fusion-surface-a3/README.md) retain 600 rank samples across the standalone AllReduce baseline and matched ReduceScatter experiment, with the missing AllReduce binary reported separately.
