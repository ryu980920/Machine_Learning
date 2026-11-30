# SVC/KNN 2차 Fine Tuning — 실제 실행 현황

UTC snapshot: 2026-11-30 00:54:26. Seed 42, development 1280장, independent Test 미사용. 기존 최종 모델 선정 변경 없음.

## Full Training 및 공식 Validation

| Step | 조건 | 정답 | Accuracy | Precision | F1 | 개발 gate | 공식 정답 | 상태 |
|---|---|---:|---:|---:|---:|---|---:|---|
| STEP00 | baseline_official | — | — | — | — | — | 19003 | 공식 평가 완료 |
| STEP04 | targeted_aspect_100_per_class | — | — | — | — | — | — | Full 미완료 |
| STEP06 | geometry_weight0.05 | — | — | — | — | — | — | Full 미완료 |
| STEP06 | geometry_weight0.1 | 1211 | 94.6094% | 94.7532% | 94.5932% | False | — | not run: development gate failed |
| STEP07 | PCA128 | 1208 | 94.3750% | 94.5187% | 94.3667% | False | — | not run: development gate failed |
| STEP09 | C2G2_TW2 | 1210 | 94.5312% | 94.6832% | 94.5080% | True | 19003 | complete vectorized/native cross-check |
| STEP09 | C2G2_SW1.5 | 1214 | 94.8438% | 94.9679% | 94.8195% | True | — | pending |
| STEP09 | C2G2_SW1.5_TW2 | — | — | — | — | — | — | Full 미완료 |

## Pilot (8,528행 기준; Full 결과와 직접 비교 금지)

| Step | 조건 | 정답 | 개발 gate |
|---|---|---:|---|
| STEP00 | pilot_control | 1184 | 기준 |
| STEP01 | C1.5_G2 | 1183 | False |
| STEP01 | C2.5_G2 | 1184 | False |
| STEP01 | C3_G2 | 1184 | False |
| STEP01 | C4_G2 | 1182 | False |
| STEP02 | C2_G1.5 | 1179 | False |
| STEP02 | C2_G2.5 | 1184 | False |
| STEP02 | C2_G3 | 1183 | False |
| STEP02 | C2_G4 | 1178 | False |
| STEP03 | C2.5_G2.5 | 1183 | False |
| STEP03 | C3_G2.5 | 1182 | False |
| STEP03 | C3_G3 | 1182 | False |
| STEP03 | C4_G3 | 1182 | False |
| STEP03 | C4_G4 | 1178 | False |
| STEP04 | targeted_aspect_100_per_class | 1185 | True |
| STEP04 | targeted_shear_100_per_class | 1183 | False |
| STEP05 | HOG_c14_b2_o9 | 1169 | False |
| STEP05 | HOG_c4_b2_o9 | 1173 | False |
| STEP05 | HOG_c7_b1_o9 | 1145 | False |
| STEP05 | HOG_c7_b2_o12 | 1181 | False |
| STEP05 | HOG_c7_b2_o18 | 1178 | False |
| STEP05 | HOG_c7_b2_o6 | 1184 | False |
| STEP05 | HOG_c7_b3_o9 | 1182 | False |
| STEP06 | geometry_weight0.05 | 1193 | True |
| STEP06 | geometry_weight0.1 | 1194 | True |
| STEP07 | PCA128 | 1187 | True |
| STEP07 | PCA192 | 1183 | False |
| STEP07 | PCA256 | 1184 | False |
| STEP07 | PCA64 | 1183 | False |
| STEP08 | keep0.5 | 1175 | False |
| STEP08 | keep0.75 | 1178 | False |

## KNN matched batch1

```json
{
  "utc": "2026-11-30T00:46:02Z",
  "family": "KNN",
  "step": "STEP13",
  "condition": "matched_batch1",
  "status": "STOPPED",
  "repeat": 1,
  "images": 384,
  "mean_ms": {
    "baseline": 230.7479409765625,
    "PCA128": 50.58936613020834,
    "PCA160": 59.407060843749996
  },
  "mismatches": {
    "baseline": 0,
    "PCA128": 0,
    "PCA160": 0
  },
  "reason": "Native sklearn timing too slow for current execution session; preserve completed blocks. Alternative exact KNN backend is separately measured; not a completed native formal benchmark."
}
```
Native sklearn end-to-end 측정. 완료된 block만 사용. 1280×5 완주 전에는 formal completion이 아님. 동시 SVC workload 및 CPU affinity 기록 참조.

## 누락/오류 처리
- 기존 logger의 중복 키 오류로 최초 C2G2_TW2 및 SW1.5 개발 지표는 저장됐으나 체크포인트가 유실됨. 원본 오류 및 재실행 기록 보존.
- pairwise recovery는 별도 구현이며 원본 native 학습시간과 합치지 않는다. 재구성 모델은 기존 개발 예측 전체 일치 검증 및 official vector/native cross-check를 수행한 경우만 확인 완료로 기록.
- 신규 우수 조건 조합은 단독 Full/official gate 통과 후에만 수행 가능. 해당 행이 없는 조합은 미실행.
- 미완료 수치를 추정하지 않으며 원본/교수님 Test 미사용.
