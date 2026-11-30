# FT3 — 2026-11-30 실행 결과 및 검증 로그

## GitHub Runner
- 기존 Round2 상세 182개 파일 main 반영: dfe9f1d38d13e68654a739b9f049d3fec8b86435.
- Runner code: 65be5e923311fc4905bb3f875ca422a56a57da6b. Run 46332316382: 4 jobs success.
- 학습은 공개 학습 원본만 사용. 비공개 1280 개발 평가는 로컬. 체크포인트 SHA-256 검증. 모델 교체 없음.

## SVC Full / official
| condition | correct | acc % | P % | F1 % | BDC | official | guardrails |
|---|---:|---:|---:|---:|---:|---:|---|
| C2G2_SW1.5 | 1214 | 94.8438 | 94.9679 | 94.8195 | 214 | 19002 | True |
| C2G2_SW1.5_TW2 | 1212 | 94.6875 | 94.8292 | 94.6610 | 212 | 19004 | True |
| geometry_weight0.05 | 1213 | 94.7656 | 94.8816 | 94.7397 | 213 | 19020 | True |
| targeted_aspect_100_per_class | 1210 | 94.5312 | 94.6822 | 94.5003 | 212 | 19005 | True |

SVC 공식 검증은 기존 RBF OVO vectorized 계산과 native 개발 1280장 및 공식 stratified 640장 결과 일치 검증. Fit 시간은 Runner 환경별 측정값이며 순수 성능 비교의 근거로 단정하지 않음.

## KNN Full remedies
PCA160을 신규 실험의 control로 사용하고 원래 승인된 KNN 기준 1182/1280, BDC 203, 공식 최소 18837도 별도 적용. PCA160 기준 엄격 추가 gate는 모두 실패했으나 원래 기준은 5조건 통과, 공식 검증도 5조건 완료.
| condition | correct | P % | F1 % | BDC | original gate | official |
|---|---:|---:|---:|---:|---|---:|
| FT3-KNN-ADAPT-0.55-K5 | 1183 | 92.7096 | 92.4171 | 205 | True | 18862 |
| FT3-KNN-ADAPT-0.55-K7 | 1184 | 92.7792 | 92.4938 | 205 | True | 18864 |
| FT3-KNN-ADAPT-0.65-K5 | 1183 | 92.7096 | 92.4171 | 205 | True | 18862 |
| FT3-KNN-ADAPT-0.65-K7 | 1185 | 92.8710 | 92.5710 | 205 | True | 18866 |
| FT3-KNN-ADAPT-0.75-K5 | 1176 | 92.2685 | 91.8773 | 199 | False | — |
| FT3-KNN-ADAPT-0.75-K7 | 1179 | 92.3782 | 92.0844 | 201 | False | — |
| FT3-KNN-WHITEN-0.1 | 1183 | 92.6914 | 92.4096 | 204 | True | 18862 |
| FT3-KNN-WHITEN-0.25 | 1174 | 92.2371 | 91.7489 | 200 | False | — |
| FT3-KNN-WHITEN-0.5 | 1154 | 91.0127 | 90.2134 | 187 | False | — |

## Additional pilot remedies
Pilot train 8528, same previous subset. KNN 1139 / SVC 1184 baseline. Full results와 직접 비교 금지.
| condition | correct | BDC | pilot gate |
|---|---:|---:|---|
| FT3-KNN-PILOT-CLASS-AUG | 1137 | 181 | False |
| FT3-KNN-PILOT-HOG-SUPP-0.05 | 1145 | 184 | True |
| FT3-KNN-PILOT-HOG-SUPP-0.1 | 1145 | 184 | True |
| FT3-SVC-PILOT-DIVERSE-0.5 | 1178 | 204 | False |
| FT3-SVC-PILOT-DIVERSE-0.75 | 1179 | 204 | False |
| FT3-SVC-PILOT-GEOM-0.025 | 1191 | 209 | True |
| FT3-SVC-PILOT-GEOM-0.075 | 1193 | 213 | True |
| FT3-SVC-PILOT-GEOM-shape | 1195 | 213 | True |
| FT3-SVC-PILOT-GEOM-stroke | 1184 | 207 | False |
| FT3-SVC-PILOT-PCA160 | 1185 | 211 | True |

## Native matched timing — partial, isolated
Local SVC evaluation and pilot process had exited. 96/6400 per model, 3/200 blocks; no prediction mismatches. All calls batch1 end-to-end native.
| model | mean ms |
|---|---:|
| baseline | 130.0370 |
| PCA128 | 15.6328 |
| PCA160 | 21.6982 |
| PCA160_adaptive_0.65_K7 | 22.1279 |

No formal full 1280 × 5 completion. Resume with identical environment and input hashes; completed blocks retained. Session IDs and per-block results preserved.

## Step10 and remaining work
Run 46333466076 geometry .05 + SW1.5, geometry .05 + TW2, geometry .05 + both: in progress at snapshot; no performance values. Targeted aspect also passed; combination with it not yet run. New Pilot passes require full training before selection. KNN formal latency remains incomplete, and SVC candidate matched latency not yet measured.
KNN strongest full candidate: PCA160 + target-related adaptive, threshold .65 / K7, 1185/1280, official 18866/19200. SVC strongest development candidate: C2G2_SW1.5 1214/1280, official 19002/19200. Geometry .05 gives highest current official count 19020/19200. No approval or final model replacement. Repeated development evaluations are not independent test performance.
