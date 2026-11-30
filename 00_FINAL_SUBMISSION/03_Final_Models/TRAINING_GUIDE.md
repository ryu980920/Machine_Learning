# Training and inference separation

All 10 approved checkpoints are provided in `models/`; inference does not train. All ten passed a three-image synthetic inference smoke test. `predict.py` is SHA-pinned. Full retraining and fresh independent test were not performed as part of the reorganization.

## Unchanged eight models
Extract the team dataset package; give `train_original.py` the `development` directory containing `official_development_only.npz`, `handmade_training_only.npz`, `source_audit.json`. Example:

```bash
python train_original.py --family MLP_Normal --development /path/to/development --out new_refit_mlp
```

The output is a distinct historical-recipe refit, not a replacement; use the existing frozen hash for final inference. `final_benchmark.py` and the original source functions in `feature_kit/` are frozen.

## SVC Combined
Exact selected training runner: `07_fine_tuning/08_followup_20261130/runner/fit_remaining.py` at source commit `464b94ae5350ab4d187713c0581ccb4046933303`, case `geometry005_SW15`. In a checkout of that commit, make BENCH_ROOT point to a folder containing audited `development/` and `sources/` (extract `main_source.tar.gz` and `extra_trees_source.tar.gz` from the dataset package there). Then run:

```bash
BENCH_ROOT=/path/to/bench python -u 07_fine_tuning/08_followup_20261130/runner/fit_remaining.py --case geometry005_SW15 --out /path/to/new-run
```

The already selected binary is retained in this package; the original Actions run 46333466076 and artifact 15339815595 are recorded.

## KNN Combined
PCA fit on frozen 113920x1108 training features, retains 160 of 512 components; conditional K7 vote and BLAS backend. Frozen source from Actions artifact 15097432745 (run 45777648203), SHA verified by `build_release.py`. Rebuild with `python build_release.py --knn-source <original-model.joblib> --svc-source models/SVC_Combined.joblib --out <new-folder>`. Original source may also be refit with the frozen training recipe but new hash/prediction parity must be separately validated.

All training excludes Original Test, Professor Test, private 1280-image development evaluation images. Full source archive has original relative paths.
