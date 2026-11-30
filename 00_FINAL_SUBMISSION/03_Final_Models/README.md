# 원본 10개 팀 모델 + 별도 최종 Fine Tuning 2개

- **원본 10개:** 2026-11-26 동결 모델 그대로. SVC Combined C=1/gamma=scale, KNN Combined K=3, 두 모델 모두 CoM→Deskew→Pixel/HOG 20:80 (1108 features). [Manifest](MODEL_MANIFEST.json) · [추론 Notebook](notebooks/) · [학습 가이드](TRAINING_GUIDE.md).
- **최종 FT 2개:** [Fine_Tuning_Final](Fine_Tuning_Final/README.md). SVC Geometry 5%+SW1.5, KNN PCA160+Adaptive K7. 원본 10개에 덮어쓰지 않는다.

```bash
python -m pip install -r requirements.txt
python predict.py --family SVC_Combined --input your_input.npz --out original_predictions.csv
```

원본 가중치는 `models/<family>.joblib`, FT 가중치는 `Fine_Tuning_Final/models/`에 별도로 배치한다. SHA 검증 필수. 상위 폴더의 기존 approved_inference.py 등 FT 관련 파일은 과거 패키지 호환용이며 원본 10개 추론에는 사용하지 않는다. [정정 로그](EXP-MODEL-SCOPE-CORRECTION-20261130.md). 이번 정정은 신규 모델 실행/재학습/독립 Test를 포함하지 않는다.
