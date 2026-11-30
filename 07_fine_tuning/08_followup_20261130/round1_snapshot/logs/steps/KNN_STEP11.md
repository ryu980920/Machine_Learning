# EXP-FT2-KNN-011 — 투표 가중치·표본 선별
상태: 측정 완료

비교: FULL_DEV는 동일 full 기준, NEW_STRATIFIED_PILOT_8528_BASE는 신규 8528행 pilot 기준만 사용. Pilot 통과는 full 채택이 아님. Seed42/threads2, 개발 1280장.

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC 정답 | 개발 gate | fit s | batch predict s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| stratified_keep0.5 | FULL_DEV | 56958 | 1171 | 91.4844 | 91.8732 | 91.5101 | 200 | FAIL | — | — |
| stratified_keep0.75 | FULL_DEV | 85437 | 1169 | 91.3281 | 91.6842 | 91.3138 | 195 | FAIL | — | — |
| target_vote1.1 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1139 | 88.9844 | 89.7600 | 89.0435 | 185 | FAIL | — | — |
| target_vote1.25 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1139 | 88.9844 | 89.7298 | 89.0387 | 185 | FAIL | — | — |
| target_vote1.5 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1139 | 88.9844 | 89.7298 | 89.0387 | 185 | FAIL | — | — |

상세 조건, 개별 클래스 정밀도/재현율/F1, 혼동행렬 및 시간은 results/<family>/<step>/<condition>/, 시작·종료·오류는 logs/*.jsonl 참조. 정식 단일 이미지 추론 시간과 batch 전체시간을 구분.
