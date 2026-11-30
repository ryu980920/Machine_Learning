# KNN_STEP12: Local HOG supplement promotion

Test whether low-weight HOG cell=4 supplementary information improves on the frozen 1108-dimensional Pixel-HOG representation. Full 113920 rows, identical base row order; 5% and 10% supplement, K=3 Euclidean distance weighting, 2404 dimensions.

Gate: compare against frozen approved KNN (1182 correct) or approved SVC C2_G2 (1209), higher accuracy and macro F1, precision no decrease, B/C/D improvement, protected 0/8/6 loss ≤2 each, official floor 18837 or 18984. Original Test and professor Test excluded.

| Condition | Correct | Macro P | Macro F1 | B/C/D | Official | Pass |
|---|---:|---:|---:|---:|---:|---|
| FT4-KNN-HOG-SUPP-0.05 | 1181 | 92.605480% | 92.258368% | 201 | — | False |
| FT4-KNN-HOG-SUPP-0.1 | 1185 | 92.957374% | 92.573290% | 202 | — | False |

Per-class, confusion matrices and timing/runner manifests are in the corresponding results directory. Failed dev gates were not evaluated on official validation. Training/eval timing is descriptive; native matched Batch1 is separate.
