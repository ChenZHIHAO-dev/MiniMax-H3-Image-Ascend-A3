# PR #12345 current remote head validation

Independent fetch from public GitHub: commit `7d27aa329096bf1c1f098d895a1f7bac4956515f`, tree `a072f43c79c3c001cd8d678d054ddb8710dccb66b`. Exact source checked without modifying source or installing global packages. Hardware Ascend910_9382 (24 AIC, 48 AIV, eight CPU-affinity cores). Execution imports the exact real NPU kernel, dispatcher and benchmark with an isolated top-level package initializer to avoid the image's unrelated dependency import issue. Eagle is absent in the installed image.

## Dynamic length and cold compilation

With a genuinely empty `TRITON_CACHE_DIR`, Q/KV heads 28/28, BF16, head dimension 128, nine distinct enabled sequence lengths `128,129,256,512,513,768,1024,1536,2048` followed by `128,1024,513` produced 12 real fused kernel launches. Every enabled output matched the default path bit-for-bit for Q, K and V, and V pointer/stride/alias were preserved. One pre/post JIT hook pair at 128 tokens shared the same cache key `8f241d4860733736ea35954bfc82532ac9326e25336ffea878b31d7fa8be24c5`; the subsequent 11 launches generated zero new compilation events. The cache contained one joint-kernel `.npubin` and one kernel compilation directory, along with ancillary launcher artifacts. This measures Triton specialization events rather than individual backend compiler passes.

## Boundary dispatch and latency, native 24 AIC

7/7 exact output and V alias checks passed; selected cases called the joint route once and the default route once during the off/on correctness comparison. Out-of-domain cases bypassed `try_joint` and made two default provider calls. ABBA and BAAB results below use 20 repeats/order, NPU events, and exclude provider observation. Relative improvement is `100 × (1 − on/off)`.

| Q/KV heads | Tokens | Provider with optimization enabled | ABBA off → on (µs) | BAAB off → on (µs) | Improvement, both orders |
|---|---:|---|---:|---:|---:|
| 28/28 | 2048 | joint | 562.24 → 300.33 | 546.74 → 337.04 | 46.58%, 38.35% |
| 28/28 | 2049 | native fallback | 482.04 → 480.79 | 474.62 → 484.55 | 0.26%, −2.09% |
| 28/28 | 8192 | native fallback | 1049.09 → 1048.16 | 1035.37 → 1035.63 | 0.09%, −0.03% |
| 56/56 | 1024 | joint | 470.40 → 333.86 | 483.08 → 335.14 | 29.03%, 30.62% |
| 56/56 | 1025 | native fallback | 480.03 → 481.35 | 465.04 → 479.90 | −0.28%, −3.20% |
| 28/8 | 2048 | joint | 480.44 → 330.82 | 479.88 → 331.23 | 31.14%, 30.98% |
| 28/8 | 2049 | native fallback | 487.91 → 469.22 | 485.76 → 488.97 | 3.83%, −0.66% |

All selected shapes improved in both orders. The maximum native fallback variation was a 3.20% increase, 14.86 µs absolute. Both runs exited code 0. The final device check reported healthy/idle on both chips, no running NPU user processes, HBM usage 3167/2891 MiB.

## Artifact identity

`pr12345-7d27aa3-npu-evidence.tar.gz` (9462 bytes), SHA-256 `a34248a9a9eb7259bd29f7f127f452dd596c6774d2fc5d4ea10df85e36e772be` contains exact wrapper code, cache JSON incl. events, all raw ABBA/BAAB rows, return codes, source hashes and health log.

* `vllm_omni/platforms/npu/layers/qk_norm_rope.py`: `a6ed446f1742c6d3ff1d362f6babe245e768cc7d1040330fa7ce7c0c86e76bbd`
* `vllm_omni/diffusion/layers/fused_qk_norm_rope.py`: `641d2418cec27956b28c8b297fccb7297b7e5b9a8862969a7b223763f1caa52b`
* `benchmarks/diffusion/benchmark_npu_joint_qk_rope.py`: `19779c045bfd564ac17ccc831abb31690a56b52210157daf35c922537bf25d1b`
* `vllm_omni/diffusion/envs.py`: `e8c0a6bc9a730a5896dcaa58109ad0a683243b98687d2e70892cacae92be14d0`

Remote evidence directory `<LOCAL_PATH>`.
