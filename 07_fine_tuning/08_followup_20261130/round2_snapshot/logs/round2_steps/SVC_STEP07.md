# EXP-FT2-SVC-07 — 연속 실측 로그

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC | Gate | 공식 | 상태 |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| PCA128 | FULL_DEV | 82080 | 1208 | 94.3750 | 94.5187 | 94.3667 | 213 | False | — | not run: development gate failed |
| PCA128 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1187 | 92.7344 | 92.9497 | 92.7258 | 212 | True | — | pilot only; official validation not executed |
| PCA192 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1183 | 92.4219 | 92.5936 | 92.4000 | 211 | False | — | pilot only; official validation not executed |
| PCA256 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1184 | 92.5000 | 92.6907 | 92.4800 | 211 | False | — | pilot only; official validation not executed |
| PCA64 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1183 | 92.4219 | 92.6310 | 92.4132 | 209 | False | — | pilot only; official validation not executed |

실행 시각·조건·오류 및 재현 코드: logs/*.jsonl, code/*.py. 미완료는 ROUND2_REPORT.md 참조.
