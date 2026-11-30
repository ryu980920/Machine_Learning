# SVC_STEP06: Shape feature promotion

Change only appended geometric feature representation: all 6 features at 2.5%/7.5%, or shape subset indices [0,1,2] at 5% (renormalized). Full 82080 rows, C=2, gamma multiplier=2, original weight 1.

Gate: compare against frozen approved KNN (1182 correct) or approved SVC C2_G2 (1209), higher accuracy and macro F1, precision no decrease, B/C/D improvement, protected 0/8/6 loss ≤2 each, official floor 18837 or 18984. Original Test and professor Test excluded.

| Condition | Correct | Macro P | Macro F1 | B/C/D | Official | Pass |
|---|---:|---:|---:|---:|---:|---|
| geometry_shape005 | 1214 | 94.966472% | 94.825795% | 213 | 19023 | True |
| geometry_weight0.025 | 1214 | 94.952864% | 94.816529% | 214 | 19019 | True |
| geometry_weight0.075 | 1213 | 94.899112% | 94.743034% | 212 | 19027 | True |

Per-class, confusion matrices and timing/runner manifests are in the corresponding results directory. Failed dev gates were not evaluated on official validation. Training/eval timing is descriptive; native matched Batch1 is separate.
