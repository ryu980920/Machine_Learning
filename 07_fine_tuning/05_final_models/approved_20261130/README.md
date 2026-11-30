> **범위 정정:** 이 릴리스는 별도 최종 Fine Tuning 2개 전용이며 원본 10개 팀 모델을 교체하지 않는다. [정정 기록](../../../00_FINAL_SUBMISSION/03_Final_Models/EXP-MODEL-SCOPE-CORRECTION-20261130.md).

# Approved SVC / KNN Combined — 2026-11-30

사용자 승인에 따른 최종 모델 교체용 로컬 패키지. `models/`의 두 joblib과 SHA-256 검증형 `approved_inference.py`, 동결 전처리 코드 `feature_kit/`, 의존성, 재현 코드와 검증 로그 포함. 1,280장 비공개 평가 이미지, 개별 예측 및 원본/교수님 Test 데이터 미포함. 모델 바이너리는 공개 저장소에 커밋하지 않는다. 훈련된 KNN 특징 및 SVC support vectors가 포함되므로 팀 내부의 신뢰된 파일로 취급한다.

## 실행
```bash
python -m pip install -r requirements.txt
python approved_inference.py --family KNN_Combined --kit feature_kit --model models/KNN_Combined.joblib --input your_input.npz --out knn_predictions.csv
python approved_inference.py --family SVC_Combined --kit feature_kit --model models/SVC_Combined.joblib --input your_input.npz --out svc_predictions.csv
```
입력 NPZ: `X` 또는 `img`, 이미지당 28×28, grayscale 0~255, 원래 데이터셋 foreground convention, 빈 foreground 제외. 기존 출력 덮어쓰기 금지. 신뢰된 체크포인트만 로드. scikit-learn 1.8.0 등 pinned runtime. `Final_Inference.ipynb`에서 같은 실행 가능.

## 선정 및 검증
- KNN: PCA512 fit → 상위160 유지, K3 거리 투표, 저신뢰(<.65) B/C/D 관련 예측에 K7 조건부 적용, BLAS screening + float64 refine + native cutoff-tie fallback. 1185/1280, official 18866/19200. 최적화 구현의 이전 6400회 측정 9.282ms, 기준 41.449ms. 네이티브 측정은 96/6400 부분 기록.
- SVC: Geometry .05 + C=2, gamma=2.562485560459944, handmade weight=1.5, 1215/1280, official 19018/19200. 이전 6400회 matched native timing 24.081ms (reproduced C2_G2 23.324ms). 원래 승인 C2_G2 바이너리와 시간 기준 재학습 바이너리의 SHA는 다름.
- 패키지 검증: KNN raw 1280장 전체, SVC cached feature 1280장 및 raw 16장 smoke; 두 모델 CM 완전 일치. SVC raw 1280장 새 재검증은 시간 제한으로 중단; 기존 Round4의 6400회 검증과 동일한 체크포인트 및 변환 로직 사용. 기존 공식 19200장 결과를 재인용하며 이 릴리스에서 공식 평가를 다시 실행하지 않음.
- 1,280장은 반복 사용한 개발 데이터이며 독립 Test 아님. 기존 8개 모델 선정 변경 없음. 원래 10개 모델 평가 이력 보존.

GitHub: https://github.com/ryu980920/Machine_Learning/tree/main/07_fine_tuning/05_final_models
