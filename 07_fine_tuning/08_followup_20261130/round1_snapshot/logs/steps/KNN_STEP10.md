# EXP-FT2-KNN-010 — 특징별 거리·whitening
상태: 측정 완료

비교: FULL_DEV는 동일 full 기준, NEW_STRATIFIED_PILOT_8528_BASE는 신규 8528행 pilot 기준만 사용. Pilot 통과는 full 채택이 아님. Seed42/threads2, 개발 1280장.

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC 정답 | 개발 gate | fit s | batch predict s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| PCA128_whiten | FULL_DEV | 113920 | 1122 | 87.6562 | 88.7359 | 87.6992 | 180 | FAIL | — | — |
| block_distance_pixel0.15 | FULL_DEV | 113920 | 1180 | 92.1875 | 92.3872 | 92.1701 | 203 | FAIL | — | — |
| block_distance_pixel0.25 | FULL_DEV | 113920 | 1175 | 91.7969 | 92.1465 | 91.8039 | 202 | FAIL | — | — |
| block_distance_pixel0.3 | FULL_DEV | 113920 | 1170 | 91.4062 | 91.7702 | 91.4108 | 201 | FAIL | — | — |

상세 조건, 개별 클래스 정밀도/재현율/F1, 혼동행렬 및 시간은 results/<family>/<step>/<condition>/, 시작·종료·오류는 logs/*.jsonl 참조. 정식 단일 이미지 추론 시간과 batch 전체시간을 구분.
