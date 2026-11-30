# KNN STEP13: optimized matched end-to-end timing

Original native timing from Round3 remains partial (96/6400 each). This distinct optimized implementation uses training-only cached norms, BLAS distance screening, float64 refinement and native fallback at cutoff ties. Four models, same 1280 private images, 5 repeats, 16 warmup, 200 atomic blocks, threads2. No concurrent local model training/evaluation during timed calls. Each call independently computes features and prediction; no cached evaluation predictions used as the classifier. Every result compared with the stored native reference.

- Baseline: 41.449487047 ms
- PCA128: 8.770502724 ms
- PCA160: 9.618385302 ms
- PCA160 + Adaptive K7: 9.282219542 ms
- Candidate reduction: 77.605948340%
- 6400 measurements per model; 25600 calls, 0 prediction mismatches.

No global equivalence claim beyond measured development images. Native and optimized measurements are separate. Do not adopt the implementation or candidate until leader approves.
