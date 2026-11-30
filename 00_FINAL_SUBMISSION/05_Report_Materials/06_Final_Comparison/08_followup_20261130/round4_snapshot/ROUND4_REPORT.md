# Round 4: full evaluation and timing

UTC snapshot 2026-11-30T02:02:00.283869+00:00. 13 actual full development conditions (11 SVC, 2 KNN). All 11 SVC conditions passed the original accuracy guardrails; both KNN local HOG conditions failed. The 3 SVC combinations and 2 KNN HOG results were recovered from the previous interrupted local execution, and the remaining 8 SVC conditions were evaluated this continuation. No independent test, no automatic adoption.

## Full development / official validation

| Family | Condition | Correct / 1280 | Accuracy | Macro Precision | Macro Recall | Macro F1 | B/C/D correct | Dev gate | Official correct / 19200 | Official gate | Fit s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| KNN | FT4-KNN-HOG-SUPP-0.05 | 1181 | 92.265625% | 92.605480% | 92.265625% | 92.258368% | 201 | False | — | — | 1.1974 |
| KNN | FT4-KNN-HOG-SUPP-0.1 | 1185 | 92.578125% | 92.957374% | 92.578125% | 92.573290% | 202 | False | — | — | 0.5774 |
| SVC | PCA160 | 1210 | 94.531250% | 94.684375% | 94.531250% | 94.521223% | 214 | True | 18999 | True | 31.2155 |
| SVC | aspect_SW15 | 1213 | 94.765625% | 94.907660% | 94.765625% | 94.739670% | 213 | True | 19003 | True | 211.9138 |
| SVC | aspect_SW15_TW2 | 1212 | 94.687500% | 94.841348% | 94.687500% | 94.664600% | 212 | True | 19002 | True | 219.5850 |
| SVC | aspect_TW2 | 1210 | 94.531250% | 94.695373% | 94.531250% | 94.511560% | 212 | True | 19005 | True | 216.6888 |
| SVC | aspect_geometry005 | 1213 | 94.765625% | 94.881625% | 94.765625% | 94.739675% | 213 | True | 19023 | True | 236.1543 |
| SVC | geometry005_SW15 | 1215 | 94.921875% | 95.035082% | 94.921875% | 94.900996% | 213 | True | 19018 | True | 390.1929 |
| SVC | geometry005_SW15_TW2 | 1214 | 94.843750% | 94.965471% | 94.843750% | 94.818506% | 212 | True | 19017 | True | 208.9226 |
| SVC | geometry005_TW2 | 1213 | 94.765625% | 94.883339% | 94.765625% | 94.746158% | 213 | True | 19023 | True | 280.1926 |
| SVC | geometry_shape005 | 1214 | 94.843750% | 94.966472% | 94.843750% | 94.825795% | 213 | True | 19023 | True | 249.1093 |
| SVC | geometry_weight0.025 | 1214 | 94.843750% | 94.952864% | 94.843750% | 94.816529% | 214 | True | 19019 | True | 263.4098 |
| SVC | geometry_weight0.075 | 1213 | 94.765625% | 94.899112% | 94.765625% | 94.743034% | 212 | True | 19027 | True | 170.4634 |

Training preparation, fit and batch prediction seconds in summary.csv. Batch prediction times were obtained during evaluation and are not the isolated formal Batch1 latency benchmark. GitHub runner hardware differs by job; training times are descriptive, not a controlled speed ranking. Official SVC evaluation used vectorized RBF OVO with full native 1,280 development cross-check and 640 stratified official sample cross-check. No model or private prediction array is included in public logs.

## Decision

Development accuracy leader: geometry005_SW15 = 1215/1280, official 19018/19200. Official accuracy leader among the Round4 conditions: geometry_weight0.075 = 1213/1280, official 19027/19200. PCA160 = 1210/1280, 18999/19200, fit 31.2155 s, an accuracy-gate-passing speed alternative (not adopted). KNN PCA160 + selective adaptive K7 / confidence .65 from Round3 remains the accuracy-gate-passing KNN candidate (1185/1280, 18866/19200); HOG .10 had the same development correct count but B/C/D 202 < frozen baseline 203, so not promoted. No further unbounded combinations are treated as required; all pre-registered full conditions have measurements.

## Timing

- KNN_native_timing: 96/6400 per model; means ms {"baseline": 130.03704429166666, "PCA128": 15.632751135416667, "PCA160": 21.69819975, "PCA160_adaptive_0.65_K7": 22.127926125000002}; mismatches {"baseline": 0, "PCA128": 0, "PCA160": 0, "PCA160_adaptive_0.65_K7": 0}; formal count complete = False. Separate native and BLAS methods. Prior Round3 blocks are counted only in the Round3 protocol and not combined with a changed environment.
- SVC_timing_geometry005_SW15: 6400/6400 per model; means ms {"baseline": 23.32412551703125, "geometry005_SW15": 24.081273486875}; mismatches {"baseline": 0, "geometry005_SW15": 0}; formal count complete = True. Separate native and BLAS methods. Prior Round3 blocks are counted only in the Round3 protocol and not combined with a changed environment.
- KNN_blas_timing: 6400/6400 per model; means ms {"baseline": 41.44948704671875, "PCA128": 8.770502724375, "PCA160": 9.61838530234375, "PCA160_adaptive_0.65_K7": 9.282219541875001}; mismatches {"baseline": 0, "PCA128": 0, "PCA160": 0, "PCA160_adaptive_0.65_K7": 0}; formal count complete = True. Separate native and BLAS methods. Prior Round3 blocks are counted only in the Round3 protocol and not combined with a changed environment.

The 95% development target is 1216/1280. The candidate is not an independent test result; repeated development evaluations and selection optimism apply. Final model replacement requires leader approval.

## Infrastructure

GitHub Actions runs 46333466076 and 46334737814 completed successfully. All downloaded checkpoints were SHA-256 verified against fit manifests; evaluation excludes Original Test and professor Test. Initial attempt to launch local queue using unsupported streaming execution failed before launching any fit; the two finite evaluation queues then completed. Native matched timing compares the reproduced C2_G2 checkpoint rather than an identical approved binary (approved hash differs).
