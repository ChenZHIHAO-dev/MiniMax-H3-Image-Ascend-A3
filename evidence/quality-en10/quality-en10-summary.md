# English 10 quality comparison

Both arms completed warmup plus 10 serial requests, HTTP 200, 4096x4096 PNG, 6 steps, n=1, fixed seeds 20269101–20269110. Request JSON equality and source hashes verified before/after: base 158 files, final 194 files. No model repository or public PR changes.

Base commit: a778d66654f23201c09002ccd805fa0ccadd52c7. Final: 17fb518e5519602763e3a6e0c696c912c06de19b.

OpenAI CLIP ViT-B/32 cosine mean: 0.354856 → 0.358173 (+0.9347%). Chinese-CLIP cosine mean: 0.469319 → 0.467748. CLIPScore = 2.5 * max(cosine, 0). OpenAI scaled mean 0.887139 → 0.895431. Scores computed on CPU with original score-only implementation.

Final gate FAILED: worst sample anime -2.9714% below -1% threshold; mean PSNR 21.279 dB below 28 dB. Mean relative threshold -0.3% passed. All dimensions passed. Base dimensions-only gate passed. Median request time 18.190 → 18.365 seconds (final 0.175s slower); min_speedup=0 disables a speed requirement.

Both arms: physical dual chips 24/48 cores, actual LAB136 caps20/40 on both install/DiT streams, server CPUs0–7, holder CPUs8–11, client CPUs12–15; actual 64GiB holder RSS64.03GiB; cgroup hard limit128GiB, XFS automatic selection, formal start.sh --model-dir, exclusive h3-npu.lock, no overlapping arms. Startup181/211s. Base has no SP176; final SP176 installed50 layers, small startup rows6176 inactive, formal rows16464 active blocks50 rs100 ag101.

Peak service PSS15129228/15131478KiB; HBM base56337/56057MiB, final56855/56659MiB. Cgroup peaks137438949376/137438953472 bytes. failcnt12426313→14734989→19124430; oom_kill0 in both arms. Both controllers exit0, services and holders stopped; final dual chips OK, utilization0 and no NPU processes. <PRIVATE_ACCESS>

原始 PNG、请求载荷与完整资源日志保留在非发布实验归档。本仓提供逐题 CSV、指标与 SHA-256 摘要；发布副本不包含原始图像或大归档。
