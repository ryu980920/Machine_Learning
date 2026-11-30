# Reproduction guide — Round4 candidate review (not adopted)

## Data and checkpoint restrictions
Use the prior authorized private evaluation kit and audited training sources. Do not upload the private 1280-image development set or individual predictions to the public GitHub runner/repository. Original Test and professor Test remain excluded. Full SVC training takes place on GitHub Actions using the training-only development source artifact; evaluation is local.

Required verified inputs (see Round1 audit and INPUT_MANIFEST.json):
- Final_Validation_Private_Evaluation_Kit_20261126.zip
- final-validation-development-sources.zip (artifact 15095279779)
- final-fit-KNN_Combined.zip (artifact 15097432745; inner model.joblib hash below)
- Reproduced C2_G2 checkpoint and baseline predictions, same earlier private workspace. Reproduce C2_G2 using the original repository script if unavailable; use the measured hash in the timing protocol to establish exact reference identity.

The verified frozen KNN inner checkpoint SHA-256 is `ff046fffafc27cf19bb0a3e6a997b55c2af42b9494c556d6851c3ea06a5df6d9`. The private development NPZ SHA-256 is `73de49ac0a0e05eba5099a0a8c31b332ac8abec3fd7eebbc69eb875210770f31`. Python 3.13, scikit-learn 1.8.0, NumPy 2.3.5, SciPy 1.17.0, scikit-image 0.26.0, joblib 1.5.3, 2 threads. See protocol JSON for exact environment.

## Full training and local evaluation
- Run 46333466076: three geometry + weighting combinations; run 46334737814: eight remaining promotions/combinations. All training jobs succeeded. Download model archives before artifact retention expiry. `runner_evidence/<artifact-id>/fit_manifest.json` identifies the exact checkpoint and feature recipe. No model binaries are committed to main.
- In the original private workspace, extract each artifact into a separate directory. Run `python -u code/evaluate_round4_fit.py --private <private-workspace> --out <local-output> --fit <extracted-artifact> --artifact-id <id>`; create `<local-output>/logs` first. Each evaluation validates the checkpoint SHA-256, checks development guardrails, and only then evaluates official validation. Original private layout uses `kit/`, `dev/`, `knn/`, `svc_dev_X.npy`, `SVC_STEP00_C2_G2_pred.npy`, etc., created by the earlier Round1 scripts. Copy the private kit's `development` source path as in earlier audit. See earlier snapshot code for baseline reproduction. Use a fresh output directory when changing conditions.
- `code/knn_hog_full.py` reproduces the two local HOG promotions from the previous execution. Both failed the frozen KNN gate. The candidate adaptive KNN comes from Round3, not these HOG experiments.

## Matched timing and inference
- SVC: `python -u code/svc_timing_resume.py --private <private-workspace> --out <local-output> --candidate <artifact-directory-15339815595> --max-blocks 200`. Copy measured `results/SVC-geometry005_SW15/metrics.json` into the corresponding output path for the reference count assertion. Use a new output directory for changed environment or checkpoint. Native sklearn end-to-end Batch1 timing; 16 warmup images, 5 passes of 1280. Isolate the process from other local training and evaluation.
- KNN: `python -u code/knn_blas_timing.py --private <private-workspace> --out <local-output> --max-blocks 200`. Uses the same verified frozen checkpoint, train-only 512-component PCA retaining 128 or 160 coordinates, and KNN distance votes. The optimized BLAS candidate screening and float64 refinement backend is not the original sklearn-native timing backend. Each timed call independently performs image feature extraction and neighbor search and checks its prediction against the native reference. Do not mix native and optimized block timing; each protocol has a distinct output directory. The prior native partial benchmark can be independently resumed with the Round3 `knn_timing_resume.py` and exact Round3 protocol if desired.
- Block JSON is atomic and only reusable for the identical protocol. Never count a failed/incomplete block as a successful measurement. No automatic model adoption. Repeated development data is not an independent test.
