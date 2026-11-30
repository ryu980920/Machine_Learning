# EXP-FT2-SVC-000 — 기준 재현
상태: 측정 완료

비교: FULL_DEV는 동일 full 기준, NEW_STRATIFIED_PILOT_8528_BASE는 신규 8528행 pilot 기준만 사용. Pilot 통과는 full 채택이 아님. Seed42/threads2, 개발 1280장.

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC 정답 | 개발 gate | fit s | batch predict s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| C2_G2 | FULL_DEV | 82080 | 1209 | 94.4531 | 94.6050 | 94.4137 | 211 | 기준 | 268.1005 | 24.4445 |
| pilot_control | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1184 | 92.5000 | 92.7446 | 92.4861 | 207 | 기준 | 9.8426 | 2.7273 |

상세 조건, 개별 클래스 정밀도/재현율/F1, 혼동행렬 및 시간은 results/<family>/<step>/<condition>/, 시작·종료·오류는 logs/*.jsonl 참조. 정식 단일 이미지 추론 시간과 batch 전체시간을 구분.
