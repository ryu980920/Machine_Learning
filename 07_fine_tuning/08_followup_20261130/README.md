# 2026-11-30 2차 Fine Tuning — 부분 완료
실측 개발 조건 55개(KNN 37, SVC 18; 기준 포함), 공식 PCA 2조건 추가. Seed42 threads2. 개발 1280장; 신규 pilot 8528행(기존 pilot과 다른 구성) 별도 비교. Original Test/교수님 Test 미사용. 선정 기록 변경 없음.

## KNN
| Step | 실측 결과 | 판정 |
|---|---|---|
| 00 | full 1182/1280, pilot 1139/1280 | 기준 |
| 01 | PCA128 1182, 공식 18856; 16×1 시간 screen 207.1519→64.3801ms | 정식 1280×5 미실행 |
| 02 | PCA96 1182, PCA160 1183, PCA192 1179 | PCA160 PASS |
| 03 | cell4 1128, cell14 1128 (pilot) | FAIL |
| 04 | block1 1006, block3 1140 (pilot); block3 full 1178 | full FAIL |
| 05 | orientations6 1143,12 1139,18 1134 (pilot) | FAIL |
| 06 | multiscale 1134 (pilot) | FAIL |
| 07 | aspect1140, shear1138 (pilot) | FAIL |
| 08 | stroke1143 pilot, full1180 | full FAIL |
| 09 | adaptive grid 9조건, 최고1185 | BDC gate FAIL |
| 10 | whitening1122, pixel weights .15/.25/.30=1180/1175/1170 | FAIL |
| 11 | 표본 50/75%=1171/1169; class vote pilot 1139/1139/1139 | FAIL |
| 12 | full 통과 조건 추가 없음 | 조합 SKIPPED |
| 13 | PCA160 공식 18864/19200, +8 | 정확도 gate PASS, 정식 시간 및 리더 승인 보류 |

PCA160 개발 92.421875%, P92.6759%, F1 92.4100%, BDC203→205. HOG full 원본 특징 재구성 검증 113920행, 최대 오차 6.15e-7. KNN 기존 checkpoint hash 일치.

## SVC
| Step | 조건 | 정답/1280 |
|---|---|---|
| 00 | full C2_G2 재학습 / pilot 기준 |1209/1184|
| 01 | C1.5/2.5/3/4, G2 |1183/1184/1184/1182|
| 02 | C2, G1.5/2.5/3/4 |1179/1184/1183/1178|
| 03 | C2.5G2.5/C3G2.5/C3G3/C4G3/C4G4 |1183/1182/1182/1182/1178|
| 05 | HOG cell4/cell14/block1 |1173/1169/1145|
| 05 | block3 | 실행 중 중지, 결과 없음 |
| 04,06~10 | 증강, 형상, PCA, 표본 선별, full 조합/선정 | 미실행 |

C·gamma 13조건 모두 pilot 기준 gate FAIL. Full C2_G2 P94.604998%, F1 94.413667% 기존 집계 재현, fit268.1005s, 절대 gamma2.5654337406158447. 재학습 hash와 승인 hash는 다름; 공식 미실행. 최초 OOM 후 chunked feature rebuild로 복구. SVC 후속 실험 부분 완료, 미실행 조건 성능 없음. 로컬 전달 ZIP에 Step별 상세 로그·실행 JSONL·혼동행렬·per-class CSV·코드 포함. 이 branch에는 팀원 검토 및 실측 요약만 게시. 원본 비공개 데이터·예측·모델 바이너리 미게시. Main 변경 및 merge 없음.
