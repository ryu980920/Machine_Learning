# 2026-11-30 2차 Fine Tuning — 부분 완료

- 실제 개발 추론 결과 55조건 (KNN 37, SVC 18; 기준 및 pilot 기준 포함), 공식 Validation PCA 2조건 추가.
- KNN PCA160: 1183/1280, P92.6759%, F1 92.4100%, 공식 18864/19200. 정확도 및 보호 기준 통과, 시간 정식 평가 및 승인 전.
- KNN HOG block3 / 획 두께 정규화 full 1178 / 1180. Adaptive K 최고 1185이나 BDC 개선 gate 실패. 조합 SKIPPED.
- SVC full C2_G2 재학습 1209/1280, 기존 집계 재현. 재학습 hash 불일치; 공식 미측정. 신규 pilot 기준 1184/1280. C·Gamma 13조건 모두 개발 gate 실패. HOG 일부 수행 후 종료.
- 미완료: SVC STEP04, STEP05 일부, STEP06~10, SVC 공식 재현, KNN 정식 시간 1280×5. Full 조합 실행 코드도 미작성. 실행 프로세스 중지.
- 팀원 PDF의 기존 결과와 신규 제안은 logs/TEAM_REVIEW_20261130.md. 기존 자료 검증 logs/STEP00_INPUT_AUDIT.md.
- 모든 Step별 로그 logs/steps/, 원시 집계 results/summary.csv 및 metrics.json, per_class.csv, confusion_matrix.csv, 공식 JSON, 실행 logs/*.jsonl 및 console.
- 코드 code/는 실제 실행 스크립트. 원본 private kit 및 development sources, 원본 KNN model.joblib을 별도 확보해 --private 경로에 배치해야 재실행 가능. 기존 입력과 체크포인트 SHA는 audit에 기록. 새 실행은 별도 out 경로 사용 권장.
- 개인 이미지/원본 배열/개별 예측/모델 바이너리 미포함. Original Test/교수님 Test 미사용. 신규 pilot 구성은 과거 pilot과 동일하지 않음. 기존 모델 선정 기록 변경 없음.
