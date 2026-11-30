# 원본 10개 팀 모델 평가 (11/26 동결)

| 모델 | Accuracy | 정답/1280 | Macro F1 |
|---|---:|---:|---:|
| SVC_Combined | 93.6719% | 1199 | 93.6454% |
| KNN_Combined | 92.3438% | 1182 | 92.3269% |
| KNN_Normal | 90.7031% | 1161 | 90.6898% |
| HGB_Combined | 90.3125% | 1156 | 90.3257% |
| SVC_Normal | 89.2188% | 1142 | 89.1275% |
| HGB_Normal | 88.1250% | 1128 | 88.1360% |
| MLP_Combined | 87.5000% | 1120 | 87.4422% |
| MLP_Normal | 87.4219% | 1119 | 87.5332% |
| ExtraTrees_Combined | 87.0313% | 1114 | 87.0775% |
| ExtraTrees_Normal | 85.1563% | 1090 | 85.2328% |

[10개 비교 CSV](CURRENT_10_MODEL_COMPARISON.csv) · [원본 실측](historical_20261126/results/summary.csv)

## 별도 Fine Tuning 최종 모델 2개

| 모델 | 원본 Accuracy | FT Accuracy | 개선 |
|---|---:|---:|---:|
| SVC Combined | 93.671875% | 94.921875% | +1.25%p |
| KNN Combined | 92.34375% | 92.578125% | +0.234375%p |

[FT 전용 모델](../03_Final_Models/Fine_Tuning_Final/README.md) · [기존 FT 비교](LATEST_TWO_MODEL_COMPARISON.csv) · [정정 기록](../03_Final_Models/EXP-MODEL-SCOPE-CORRECTION-20261130.md). 1,280장은 개발 평가, 독립 Test 아님. 서로 다른 환경/백엔드의 추론 시간은 혼합해 순위를 산정하지 않는다.
