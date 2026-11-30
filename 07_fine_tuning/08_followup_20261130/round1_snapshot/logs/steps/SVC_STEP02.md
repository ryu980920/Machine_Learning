# EXP-FT2-SVC-002 — Gamma 국소 탐색
상태: 측정 완료

비교: FULL_DEV는 동일 full 기준, NEW_STRATIFIED_PILOT_8528_BASE는 신규 8528행 pilot 기준만 사용. Pilot 통과는 full 채택이 아님. Seed42/threads2, 개발 1280장.

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC 정답 | 개발 gate | fit s | batch predict s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| C2_G1.5 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1179 | 92.1094 | 92.3938 | 92.1132 | 206 | FAIL | 7.8360 | 2.8490 |
| C2_G2.5 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1184 | 92.5000 | 92.7331 | 92.4876 | 209 | FAIL | 12.2533 | 4.6775 |
| C2_G3 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1183 | 92.4219 | 92.6517 | 92.4105 | 211 | FAIL | 14.5988 | 3.6132 |
| C2_G4 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1178 | 92.0312 | 92.2574 | 92.0229 | 213 | FAIL | 22.4969 | 5.1413 |

상세 조건, 개별 클래스 정밀도/재현율/F1, 혼동행렬 및 시간은 results/<family>/<step>/<condition>/, 시작·종료·오류는 logs/*.jsonl 참조. 정식 단일 이미지 추론 시간과 batch 전체시간을 구분.
