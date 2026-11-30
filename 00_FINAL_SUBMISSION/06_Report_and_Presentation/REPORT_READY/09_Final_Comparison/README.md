# 최종 비교

[실측 CSV](CURRENT_10_MODEL_COMPARISON.csv) · [Normal/Combined 차이 CSV](normal_vs_combined.csv) · [11/26 당시 10개 비교](HISTORICAL_20261126.md). 신규 그래프는 최신 CSV에서 생성한 SVG; 원본 과거 그래프는 [historical](https://github.com/ryu980920/Machine_Learning/tree/main/06_final_validation/figures).

![Accuracy](figures/01_accuracy.svg)
![F1](figures/02_macro_f1.svg)
![Precision](figures/03_macro_precision.svg)
![Official Validation](figures/04_official_validation.svg)
![Combined gain](figures/05_combined_gain.svg)

Macro Recall은 균형 80장/class에서 Accuracy와 동일. 최신 학습시간 2개 미확인, 추론 환경/백엔드 차이로 최신 전체 시간 순위 없음. 역사적 동일 환경 시간은 별도 원본 사용. 1280장은 개발용 반복 평가, 독립 Test 아님.
