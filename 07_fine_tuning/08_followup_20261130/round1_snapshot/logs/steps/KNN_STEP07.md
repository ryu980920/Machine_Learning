# EXP-FT2-KNN-007 — 취약 문자 증강
상태: 측정 완료

비교: FULL_DEV는 동일 full 기준, NEW_STRATIFIED_PILOT_8528_BASE는 신규 8528행 pilot 기준만 사용. Pilot 통과는 full 채택이 아님. Seed42/threads2, 개발 1280장.

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC 정답 | 개발 gate | fit s | batch predict s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| targeted_aspect_100_per_class | NEW_STRATIFIED_PILOT_8528_BASE | 8928 | 1140 | 89.0625 | 89.8281 | 89.1037 | 183 | FAIL | 0.0089 | 0.5711 |
| targeted_shear_100_per_class | NEW_STRATIFIED_PILOT_8528_BASE | 8928 | 1138 | 88.9062 | 89.6871 | 88.9244 | 182 | FAIL | 0.0069 | 0.5455 |

상세 조건, 개별 클래스 정밀도/재현율/F1, 혼동행렬 및 시간은 results/<family>/<step>/<condition>/, 시작·종료·오류는 logs/*.jsonl 참조. 정식 단일 이미지 추론 시간과 batch 전체시간을 구분.
