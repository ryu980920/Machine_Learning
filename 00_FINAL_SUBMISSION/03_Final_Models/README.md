# 최종 모델 10개: 학습/추론

실제 팀 내부 가중치 10개 확보 및 SHA-256 확인, 새 공통 예측 코드에서 합성 이미지 3장씩 smoke 10/10 PASS. 공개 저장소에는 가중치 없음. 팀 내부 분할 ZIP과 [MODEL_MANIFEST.json](MODEL_MANIFEST.json)으로 복원. [최종 모델별 Notebook](notebooks/) · [학습 재현 가이드](TRAINING_GUIDE.md) · [실행 검증](SMOKE_TEST.json). 기존 8개 동결 모델 유지, SVC/KNN Combined만 승인 교체. 기존 1280장은 개발 평가. 새 전체 학습/독립 평가를 수행한 것은 아님.

```bash
python -m pip install -r requirements.txt
python predict.py --family SVC_Combined --input your_input.npz --out predictions.csv
```

팀 내부 모델을 `models/<family>.joblib`에 두면 SHA 검증 후 실행한다. `feature_kit/`에 고정 원본 전처리 코드를 포함한다. 가중치 공개 업로드 금지.
