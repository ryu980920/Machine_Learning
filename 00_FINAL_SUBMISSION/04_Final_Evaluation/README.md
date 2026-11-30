# 현재 10개 모델 비교 (개발 정확도, 독립 Test 아님)

| 모델 | 버전 | Accuracy | 정답/1280 | Macro F1 |
|---|---|---:|---:|---:|
| SVC_Combined | geometry005_SW15 | 94.9219% | 1215 | 94.9010% |
| KNN_Combined | FT3-KNN-ADAPT-0.65-K7 | 92.5781% | 1185 | 92.5710% |
| KNN_Normal | 2026-11-26 frozen | 90.7031% | 1161 | 90.6898% |
| HGB_Combined | 2026-11-26 frozen | 90.3125% | 1156 | 90.3257% |
| SVC_Normal | 2026-11-26 frozen | 89.2188% | 1142 | 89.1275% |
| HGB_Normal | 2026-11-26 frozen | 88.1250% | 1128 | 88.1360% |
| MLP_Combined | 2026-11-26 frozen | 87.5000% | 1120 | 87.4422% |
| MLP_Normal | 2026-11-26 frozen | 87.4219% | 1119 | 87.5332% |
| ExtraTrees_Combined | 2026-11-26 frozen | 87.0313% | 1114 | 87.0775% |
| ExtraTrees_Normal | 2026-11-26 frozen | 85.1563% | 1090 | 85.2328% |

[현재 비교 CSV](CURRENT_10_MODEL_COMPARISON.csv) · [교체 근거](MODEL_SELECTION_APPROVAL.md) · [11/26 역사적 10모델 원본](historical_20261126/). 8개 모델은 11/26 실측값; SVC/KNN Combined는 11/30 승인 결과로 교체. 정확도는 동일 1280장 기준이나 추론 시간 환경/백엔드가 달라 최신 10개 모델의 단일 환경 속도 순위는 작성하지 않는다. 신규 KNN 전체 재학습 시간/신규 SVC total training time의 미확인 값은 비워 둔다. Original Test 및 교수님 Test 미사용.
