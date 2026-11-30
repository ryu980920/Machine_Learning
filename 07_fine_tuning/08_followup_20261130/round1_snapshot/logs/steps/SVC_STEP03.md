# EXP-FT2-SVC-003 — C×Gamma 조합
상태: 측정 완료

비교: FULL_DEV는 동일 full 기준, NEW_STRATIFIED_PILOT_8528_BASE는 신규 8528행 pilot 기준만 사용. Pilot 통과는 full 채택이 아님. Seed42/threads2, 개발 1280장.

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC 정답 | 개발 gate | fit s | batch predict s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| C2.5_G2.5 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1183 | 92.4219 | 92.6506 | 92.4103 | 209 | FAIL | 12.3044 | 5.6705 |
| C3_G2.5 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1182 | 92.3438 | 92.5847 | 92.3289 | 208 | FAIL | 12.3315 | 2.9558 |
| C3_G3 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1182 | 92.3438 | 92.5840 | 92.3359 | 210 | FAIL | 14.6006 | 3.0623 |
| C4_G3 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1182 | 92.3438 | 92.5840 | 92.3359 | 210 | FAIL | 14.3202 | 3.4508 |
| C4_G4 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1178 | 92.0312 | 92.2574 | 92.0229 | 213 | FAIL | 20.8365 | 4.2602 |

상세 조건, 개별 클래스 정밀도/재현율/F1, 혼동행렬 및 시간은 results/<family>/<step>/<condition>/, 시작·종료·오류는 logs/*.jsonl 참조. 정식 단일 이미지 추론 시간과 batch 전체시간을 구분.
