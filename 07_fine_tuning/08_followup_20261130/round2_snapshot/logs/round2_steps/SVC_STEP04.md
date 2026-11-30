# EXP-FT2-SVC-04 — 연속 실측 로그

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC | Gate | 공식 | 상태 |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| targeted_aspect_100_per_class | NEW_STRATIFIED_PILOT_8528_BASE | 8828 | 1185 | 92.5781 | 92.8021 | 92.5728 | 209 | True | — | pilot only; official validation not executed |
| targeted_shear_100_per_class | NEW_STRATIFIED_PILOT_8528_BASE | 8828 | 1183 | 92.4219 | 92.6862 | 92.4101 | 206 | False | — | pilot only; official validation not executed |

실행 시각·조건·오류 및 재현 코드: logs/*.jsonl, code/*.py. 미완료는 ROUND2_REPORT.md 참조.
