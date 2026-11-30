# EXP-FT2-SVC-005 — HOG 구조
상태: HOG block3 실행 중 종료; orientations 6/12/18 미실행

비교: FULL_DEV는 동일 full 기준, NEW_STRATIFIED_PILOT_8528_BASE는 신규 8528행 pilot 기준만 사용. Pilot 통과는 full 채택이 아님. Seed42/threads2, 개발 1280장.

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC 정답 | 개발 gate | fit s | batch predict s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| HOG_c14_b2_o9 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1169 | 91.3281 | 91.5740 | 91.2996 | 204 | FAIL | 5.0353 | 2.0475 |
| HOG_c4_b2_o9 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1173 | 91.6406 | 91.9938 | 91.6093 | 203 | FAIL | 31.1482 | 14.1182 |
| HOG_c7_b1_o9 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1145 | 89.4531 | 89.6828 | 89.4361 | 198 | FAIL | 13.0707 | 3.3890 |

상세 조건, 개별 클래스 정밀도/재현율/F1, 혼동행렬 및 시간은 results/<family>/<step>/<condition>/, 시작·종료·오류는 logs/*.jsonl 참조. 정식 단일 이미지 추론 시간과 batch 전체시간을 구분.
