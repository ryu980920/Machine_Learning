# SVC_STEP10: Passed-condition combinations

Combine previously gate-passing geometry, sample weighting, targeted weighting and aspect augmentation. Same base data, seed42, threads2, new aspect rows weight1; combinations pre-registered in runner notes.

Gate: compare against frozen approved KNN (1182 correct) or approved SVC C2_G2 (1209), higher accuracy and macro F1, precision no decrease, B/C/D improvement, protected 0/8/6 loss ≤2 each, official floor 18837 or 18984. Original Test and professor Test excluded.

| Condition | Correct | Macro P | Macro F1 | B/C/D | Official | Pass |
|---|---:|---:|---:|---:|---:|---|
| aspect_SW15 | 1213 | 94.907660% | 94.739670% | 213 | 19003 | True |
| aspect_SW15_TW2 | 1212 | 94.841348% | 94.664600% | 212 | 19002 | True |
| aspect_TW2 | 1210 | 94.695373% | 94.511560% | 212 | 19005 | True |
| aspect_geometry005 | 1213 | 94.881625% | 94.739675% | 213 | 19023 | True |
| geometry005_SW15 | 1215 | 95.035082% | 94.900996% | 213 | 19018 | True |
| geometry005_SW15_TW2 | 1214 | 94.965471% | 94.818506% | 212 | 19017 | True |
| geometry005_TW2 | 1213 | 94.883339% | 94.746158% | 213 | 19023 | True |

Per-class, confusion matrices and timing/runner manifests are in the corresponding results directory. Failed dev gates were not evaluated on official validation. Training/eval timing is descriptive; native matched Batch1 is separate.
