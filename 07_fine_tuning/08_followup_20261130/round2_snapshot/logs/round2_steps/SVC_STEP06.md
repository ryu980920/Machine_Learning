# EXP-FT2-SVC-06 — 연속 실측 로그

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC | Gate | 공식 | 상태 |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| geometry_weight0.1 | FULL_DEV | 82080 | 1211 | 94.6094 | 94.7532 | 94.5932 | 211 | False | — | not run: development gate failed |
| geometry_weight0.05 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1193 | 93.2031 | 93.4284 | 93.2042 | 212 | True | — | pilot only; official validation not executed |
| geometry_weight0.1 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1194 | 93.2812 | 93.4642 | 93.2754 | 213 | True | — | pilot only; official validation not executed |

실행 시각·조건·오류 및 재현 코드: logs/*.jsonl, code/*.py. 미완료는 ROUND2_REPORT.md 참조.
