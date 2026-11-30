# 원본 학습과 FT 추론 분리

원본 10개는 `train_original.py`로 동결 recipe 재현 가능. 재학습은 기존 체크포인트 바이트를 대체하지 않는다. `development/`에 official_development_only.npz, handmade_training_only.npz, source_audit.json 필요.

```bash
python train_original.py --family SVC_Combined --development /path/to/development --out new_refit_svc
python train_original.py --family KNN_Combined --development /path/to/development --out new_refit_knn
```

원본 추론은 `predict.py`와 SHA-pinned 원본 체크포인트 사용. 최종 FT 두 모델의 재현 및 추론은 [Fine_Tuning_Final](Fine_Tuning_Final/README.md) 및 [기존 FT 실행 가이드](../../07_fine_tuning/05_final_models/approved_20261130/README.md). SVC FT runner case geometry005_SW15, KNN FT 원본 체크포인트에서 PCA512 fit→160 retain. 새 학습/추론 검증 없음.
