# 10개 모델 연구 판단 근거 — 과거 최적화와 최신 평가 구분

| 모델 | 흐름 및 선정 판단 |
|---|---|
| MLP Normal | EXP017 46조합×3 seed=138모델, 10조합 Gate 통과. OfficialVal 96.5365%, B/8/D 최악 Family Flip 16.67%, 기존 Hand-made 92.0703%. LR .0014의 96.5521%는 Flip 21.69%로 탈락. Batch128도 공식/Shortcut 기준 미달. 0.8/1.2배 최악 3seed 평균 ≤20%, 개별 seed ≤30%. (256,128), alpha .03, LR .001, batch200, ES off, Size80%+Stroke14%+CoM. |
| MLP Combined | 4 writer OOF, Geometry, Size/Stroke, HP, 72개 전처리 모델 미채택. CMB011 7×3×4=84모델; base 92.3568%, 480장 추가 92.3307%, 438장 Bootstrap CI −0.609~+1.084%p. CMB011/base (256,), alpha .0001, LR .001, batch128, ES off, Size30%+Stroke28%+CoM. S6 Batch128 이전 Gate 실패 소급 변경 금지. |
| SVC Normal | Full baseline 61.5625%; pilot 8000장 CoM 55.8203→72.8125%, Deskew 76.7969%, HOG 89.3750%. Full HOG official 98.2656%, Hand-made 91.7188%; Hybrid 98.8698%, 91.6016%. 공식 우위로 EXP007 Hybrid 선택. Pilot C=1 gamma=scale. |
| SVC Combined | Hybrid Normal 91.6016→Combined 93.8672% OOF, HOG 93.5547%, 100% 증강 94.9219% OOF, D/B 120장 추가 95.0781% OOF. 최신 geometry005_SW15 C=2, gamma scale×2, geometry .05, weight 1.5, 1215/1280. OOF와 1280장 구분. |
| KNN Normal | 58.8281→CoM 77.8516→k3 78.7891→Deskew 86.5234→HOG 91.4453→Pixel20:HOG80 92.1875→targeted10 93.0078%. EXP014 선택/EXP015 유지; k3 distance Euclidean, CoM→Deskew, 크기·획 증강30% (.44), D/B/5/3 집중10%. BB 미채택, EXP010 pilot/중단, 일부 콘솔 전사. 과거 Official Test 이력 별도. |
| KNN Combined | OOF CMB001 69.9219%, CMB002 93.5156%, CMB003 93.7891%, CMB004/005 93.8672%. 35:65는 공식 우위이나 OOF 저하; 20:80 유지. 최신 PCA160, K3 distance, confidence<.65 및 B/C/D 조건 K7. 1182→1185/1280. |
| HistGD Normal | Colab seed42 N1 57.19%, N2 73.28%, N3 83.44%; local N7 90.66%, N9 91.45%. N4 LR .2 붕괴, N8 seed42 67.23%, N10/N11 탈락. 사전 Gate N9 대비 +.5%p, 공식 하락 ≤.3%p, writer 하락 ≤1%p, D↔0/B↔8 비증가. N9 L2=1 max_iter300. 환경 구분. |
| HistGD Combined | C1 Colab 86.41%; C3 local seeds 93.16/91.02/93.71%, C5 w41 seed43 37.66% 중단; C6 92.85/93.59/93.71%, 12 fold ≥100회. C6 C3+L2=1. 사전 Gate +.5%p, std <1.43%p, writer 하락 ≤1%p, 모든 fold ≥100. 진단 Fold 재사용 명시. |
| Extra Trees Normal | 공식 Gate 96.4688%; P00 61.6016%, P02/P03/P05 미달; P04 88.5156%, T02 89.8047%, official 97.2188%, F1 .89776. max_features18%. |
| Extra Trees Combined | 공식 Gate 96.3945%; P00 71.6797%, P04 89.5703%, T01/T02 91.0156%, T02 F1 .90994 > .90984. 동일 설정 Normal 89.8047→Combined 91.0156%. max_features18%. |

11/30 SVC: 공식 19003→19018, gate 18984, 보호 클래스 및 Precision/F1 통과, 95%까지 1장. KNN: 18856→18866, gate 18837, PCA160 1183→adaptive 1185. 엄격한 증분 gate 실패 공개; 승인 기준선 기준 채택. KNN 최적화 구현 6400회 비교 불일치 0, native 전체 시간 검증 아님. 상세 근거는 각 모델 README 및 승인 원본.

전체 개별 로그/CSV 수치 완전 대조와 원본 Fig 시각 검토는 미완료. 수치는 이미 확인한 종합 로그·사전등록·결과 CSV에서 발췌. 최신 1280장 비교와 과거 OOF를 하나의 성능 향상 곡선으로 연결하지 않는다.
