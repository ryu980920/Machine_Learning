# 최종 Fine Tuning 모델 2개 (별도 관리)

원본 10개 팀 모델은 `../MODEL_MANIFEST.json`에 유지. 이 폴더는 11/30 승인 FT 두 모델 전용. SVC geometry005_SW15 1215/1280 (94.921875%), KNN FT3-KNN-ADAPT-0.65-K7 1185/1280 (92.578125%).

[선정 Manifest](CURRENT_FINAL_MODEL_SELECTION.json) · [검증](verification.json) · [정정 기록](../EXP-MODEL-SCOPE-CORRECTION-20261130.md).

```bash
python -m pip install -r requirements.txt
python approved_inference.py --family SVC_Combined --kit ../feature_kit --model models/SVC_Combined.joblib --input your_input.npz --out svc_ft_predictions.csv
python approved_inference.py --family KNN_Combined --kit ../feature_kit --model models/KNN_Combined.joblib --input your_input.npz --out knn_ft_predictions.csv
```

비공개 FT ZIP에서는 자체 feature_kit 사용 가능. Notebook ROOT는 기존 FT ZIP 추출 위치로 지정. 이 공개 폴더에서는 상위 feature_kit 사용. 바이너리 공개 금지. 기존 FT 검증 보존, 신규 테스트 미실행.
