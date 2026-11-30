# EXP-FT2-KNN-008 — 획 두께 정규화
상태: 측정 완료

비교: FULL_DEV는 동일 full 기준, NEW_STRATIFIED_PILOT_8528_BASE는 신규 8528행 pilot 기준만 사용. Pilot 통과는 full 채택이 아님. Seed42/threads2, 개발 1280장.

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC 정답 | 개발 gate | fit s | batch predict s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| stroke_normalization_20pct | NEW_STRATIFIED_PILOT_8528_BASE | 8528 | 1143 | 89.2969 | 90.0780 | 89.3330 | 185 | PASS | 0.0080 | 0.6185 |
| stroke_normalization_full | FULL_DEV | 113920 | 1180 | 92.1875 | 92.4140 | 92.2028 | 207 | FAIL | 0.0958 | 6.7270 |

상세 조건, 개별 클래스 정밀도/재현율/F1, 혼동행렬 및 시간은 results/<family>/<step>/<condition>/, 시작·종료·오류는 logs/*.jsonl 참조. 정식 단일 이미지 추론 시간과 batch 전체시간을 구분.
