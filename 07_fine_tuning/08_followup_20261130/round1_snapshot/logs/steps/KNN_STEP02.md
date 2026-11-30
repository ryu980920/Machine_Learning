# EXP-FT2-KNN-002 — PCA 중간 차원
상태: 측정 완료

비교: FULL_DEV는 동일 full 기준, NEW_STRATIFIED_PILOT_8528_BASE는 신규 8528행 pilot 기준만 사용. Pilot 통과는 full 채택이 아님. Seed42/threads2, 개발 1280장.

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC 정답 | 개발 gate | fit s | batch predict s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| PCA160 | FULL_DEV | 113920 | 1183 | 92.4219 | 92.6759 | 92.4100 | 205 | PASS | — | 1.3494 |
| PCA192 | FULL_DEV | 113920 | 1179 | 92.1094 | 92.4674 | 92.1076 | 202 | FAIL | — | 1.4766 |
| PCA96 | FULL_DEV | 113920 | 1182 | 92.3438 | 92.5526 | 92.3308 | 206 | FAIL | — | 0.8876 |

상세 조건, 개별 클래스 정밀도/재현율/F1, 혼동행렬 및 시간은 results/<family>/<step>/<condition>/, 시작·종료·오류는 logs/*.jsonl 참조. 정식 단일 이미지 추론 시간과 batch 전체시간을 구분.
