# EXP-FT2-KNN-003 — HOG cell
상태: 측정 완료

비교: FULL_DEV는 동일 full 기준, NEW_STRATIFIED_PILOT_8528_BASE는 신규 8528행 pilot 기준만 사용. Pilot 통과는 full 채택이 아님. Seed42/threads2, 개발 1280장.

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC 정답 | 개발 gate | fit s | batch predict s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| HOG_c14_b2_o9 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1128 | 88.1250 | 88.7312 | 88.0964 | 186 | FAIL | 0.0058 | 0.3910 |
| HOG_c4_b2_o9 | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1128 | 88.1250 | 89.2873 | 88.2520 | 177 | FAIL | 0.0161 | 1.0350 |

상세 조건, 개별 클래스 정밀도/재현율/F1, 혼동행렬 및 시간은 results/<family>/<step>/<condition>/, 시작·종료·오류는 logs/*.jsonl 참조. 정식 단일 이미지 추론 시간과 batch 전체시간을 구분.
