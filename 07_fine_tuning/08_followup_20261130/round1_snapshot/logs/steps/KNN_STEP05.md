# EXP-FT2-KNN-005 — HOG orientation
상태: 측정 완료

비교: FULL_DEV는 동일 full 기준, NEW_STRATIFIED_PILOT_8528_BASE는 신규 8528행 pilot 기준만 사용. Pilot 통과는 full 채택이 아님. Seed42/threads2, 개발 1280장.

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC 정답 | 개발 gate | fit s | batch predict s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| HOG_c7_b2_o12 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1139 | 88.9844 | 89.6825 | 89.0139 | 191 | FAIL | 0.0125 | 0.6022 |
| HOG_c7_b2_o18 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1134 | 88.5938 | 89.5190 | 88.6499 | 193 | FAIL | 0.0073 | 0.7414 |
| HOG_c7_b2_o6 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1143 | 89.2969 | 90.0341 | 89.2692 | 180 | FAIL | 0.0091 | 0.4885 |

상세 조건, 개별 클래스 정밀도/재현율/F1, 혼동행렬 및 시간은 results/<family>/<step>/<condition>/, 시작·종료·오류는 logs/*.jsonl 참조. 정식 단일 이미지 추론 시간과 batch 전체시간을 구분.
