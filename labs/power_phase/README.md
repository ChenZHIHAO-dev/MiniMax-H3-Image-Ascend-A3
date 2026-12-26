# Dual-Die phase and co-load probe

The runner starts isolated NPU workers for GEMM and native attention. It compares solo, same-kind paired, mixed paired and delayed-start cases with fixed tensor shapes and stream limits. This separates shared-resource sensitivity from an end-to-end scheduling claim. It records per-worker Events, synchronized process windows and vendor `npu-smi` snapshots. An offset changes the overlap window; wall time alone does not measure energy or establish a power-cap cause.

Run in an Ascend environment from repository root; select an idle two-Die device first:

```bash
python -m labs.power_phase.npu_coload --output local/runs/power-001 --seconds 8 --repeats 2 --offset 1 --npu-id 6
```

`--npu-id` selects the board for telemetry, while worker devices follow the available torch-npu mapping; verify that mapping before use. `--cube`/`--vector` set stream limits, not physical SKU identity. `--seconds` sets each worker measurement window; `--offset` delays the second worker; `--telemetry-interval` controls sampling frequency. Noisy or unsupported telemetry remains visible in results. Tensor preparation, initialization and warmup are outside the measurement windows. Simultaneous worker stages share HBM/interconnect/power and can interfere; record the actual device identity and idle conditions with every result.

[Actual A3 co-load measurements](../../benchmarks/power-coload-a3/README.md) retain 12 measured runs and show no consistent gain from a single 1 s delayed start. Sampler readings do not establish a fixed 750 W limit.
