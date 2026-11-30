# EXP-FT2-KNN-013 — 공식 검증 및 선정
상태: PCA128/160 공식 Validation 완료, 정식 시간/최종 승인 보류

비교: FULL_DEV는 동일 full 기준, NEW_STRATIFIED_PILOT_8528_BASE는 신규 8528행 pilot 기준만 사용. Pilot 통과는 full 채택이 아님. Seed42/threads2, 개발 1280장.

| 조건 | 범위 | 학습행 | 정답 | Acc % | P % | F1 % | BDC 정답 | 개발 gate | fit s | batch predict s |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|

공식: PCA128_official = 18856/19200 (98.2083%), 공식 gate=True.

공식: PCA160_official = 18864/19200 (98.2500%), 공식 gate=True.

상세 조건, 개별 클래스 정밀도/재현율/F1, 혼동행렬 및 시간은 results/<family>/<step>/<condition>/, 시작·종료·오류는 logs/*.jsonl 참조. 정식 단일 이미지 추론 시간과 batch 전체시간을 구분.
