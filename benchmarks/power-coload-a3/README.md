# A3 sustained native co-load

Actual Ascend A3 9382 two-Die experiment, 24/48 verified Cube/Vector stream limits, six cases × two process repetitions: 12/12 measured successfully. Native LaserAttention uses BF16 Q/K and FP16 V required by this verified launch; GEMM uses BF16. The mixed dtype attention probe is separate from the model's BF16 TE/DiT precision statement.

[Results](results.json) retain per-process preparation checks, limits, exact start/end monotonic times, all Event samples and raw vendor power snapshots. [Samples](samples.csv), [power readings](power.csv) and derived [summary](summary.csv) provide convenient analysis tables. [Exact runner](runner.py) is the measured source; the shared-module lab runner is a later adaptation.

| Case | Attention median Event, ms | GEMM median Event, ms |
|---|---|---|
| Solo attention Die0, repetitions 0/1 | 15.86458 / 15.83170 | — |
| Solo attention Die1, repetitions 0/1 | 16.00915 / 15.94276 | — |
| Solo GEMM Die1, repetitions 0/1 | — | 9.15114 / 9.20126 |
| Dual attention, Die0 | 16.33650 / 16.37306 | — |
| Dual attention, Die1 | 16.24076 / 16.26621 | — |
| Attention0 + GEMM1 | 15.89379 / 15.93268 | 9.11614 / 8.88351 |
| Attention0 + GEMM1, 1 s launch offset | 15.93692 / 15.97821 | 9.34420 / 9.16418 |

Attention tensor shape is B1/H28/S16640/D128; GEMM is [16640,5376]@[5376,14336]. Each worker prepares inputs, warms three iterations and checks selected outputs against FP32 CPU reference before a common future launch. Workers record 8 s sustained windows, possibly overrun by a final iteration. Whole-window realized throughput includes per-launch host/Event synchronization, unlike Event medians. Case order reverses on the second repetition.

Simultaneous cases overlap approximately 8 s; the delayed case overlaps approximately 7 s. Mixed co-load and a one-time delay are synthetic controls for resource contention, not recurring model phase synchronization. Delayed launch did not produce a consistent Event improvement in this experiment. Native attention slows modestly under attention/attention co-load, motivating a shape- and resource-specific study.

Using only samples whose timestamps lie inside the intersection of all active worker windows ([overlap summary](power-overlap-summary.csv)), raw telemetry channels during dual attention show medians around 949–952 W and 947 W; mixed attention/GEMM around 906–910 W and 908 W. Card/chip attribution is unverified: do not add the displayed channels or infer independent per-Die power. These observations do not establish a 750 W cap, energy savings, thermal steady state or model speedup. Energy integration requires clarified sampler scope, synchronized intervals and repeated thermal controls.

Original runner SHA-256: `599b80ff5e86ac669577e9643396099fc343c0e8da57d9b450fa2305a32daa22`.

Provenance: transferred source archive SHA-256 `5b82491f61c283d613d10f57b04e09d8a00e62cac49fd121965f190cc0b19e55` was checked before reconstructing these files. The archive is excluded. Structured results preserve all measurements with only ephemeral `config.output` removed. There are 11,033 Event samples and 168 displayed power records; summary CSVs are derived from those rows.
