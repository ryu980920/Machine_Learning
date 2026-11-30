# SVC_STEP07: PCA160 promotion

Fit covariance_eigh PCA on full training features only; 160 dimensions, C=2 and gamma multiplier=2. No evaluation samples used in PCA fit.

Gate: compare against frozen approved KNN (1182 correct) or approved SVC C2_G2 (1209), higher accuracy and macro F1, precision no decrease, B/C/D improvement, protected 0/8/6 loss ≤2 each, official floor 18837 or 18984. Original Test and professor Test excluded.

| Condition | Correct | Macro P | Macro F1 | B/C/D | Official | Pass |
|---|---:|---:|---:|---:|---:|---|
| PCA160 | 1210 | 94.684375% | 94.521223% | 214 | 18999 | True |

Per-class, confusion matrices and timing/runner manifests are in the corresponding results directory. Failed dev gates were not evaluated on official validation. Training/eval timing is descriptive; native matched Batch1 is separate.
