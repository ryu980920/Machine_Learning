# 보고서용 자료 정리·검증 기록 — 2026-11-30

검토 대상 commit: 936a9b9146d9906b82c82847abe454dd3c54069f. 기존 모델/실험 원본 변경 없이 정리 자료만 추가.

## 확인 완료
- EVIDENCE_MANIFEST.csv 68행 (모델별 64 + 공통 4): 복사본 68개를 GitHub에서 각각 다시 열어 manifest의 Git blob SHA 일치 확인 (이전 15개 + 이번 53개). 원본 색인의 SHA와 일치; 전체 원천 파일의 독립 재수집은 아님.
- 원본 PNG 22개 실제 시각 확인; [Fig 사용 가이드](FIGURE_GUIDE.md) 분류: 본문/부록/정량 인용 보류. 원본 유지.
- 최신 10개 모델 Accuracy = 정답/1280 10/10, 균형 데이터 Macro Recall = Accuracy 10/10. Normal/Combined 차이 5/5 (부동소수점 최대 오차 4.5e-15%p), Fine-Tuning 정답/총수 6/6.
- 최신 SVG 7종의 숫자 라벨을 CSV 및 승인 기록과 비교 7/7 일치 (소수 2자리). 최신 2개 학습시간 미확인, 과거 동일환경 속도와 최신 backend 혼합 금지.
- 핵심 실험 수치 표본 검증: MLP EXP017/CMB012 선정, CMB005 10조건; SVC Normal 9조건 C/gamma Pilot, SVC Combined 증강 0/25/50/100 및 D/B 2434/2560; KNN Normal EXP013/014 전사값, Combined CMB005 4조건; HGB N/C 결과·L2 기준; Extra Trees T01/T02 및 writer 매칭. 모든 개별 실험 로그/수치 전수 대조는 아님.
- 기존 CSV로 발표용 대안 SVG 4개 생성 (SVC 2, KNN 2). 원본 수정 없음.

## 보고서에 반영할 주의사항

| 항목 | 검토 결과 / 사용 규칙 |
|---|---|
| HistGD N1 CM | Fig의 D→0 43.8%, B→8 44.4%는 각 160장일 때 약 70/71건. HGB_Normal_results.csv 73/75와 불일치. 동일 실행 확인 전 해당 CM 수치 인용 보류. CSV 수치는 해당 CSV 실행에만 귀속. |
| MLP CoM | 4-way CSV는 62.8516/70.8984/64.8438/77.1094%의 교차 입력 실험. BB 61.60%와 공식 Val은 그 CSV에 없음. 원본 EXP004 기록과 그래프에서 별도 인용. |
| MLP Shortcut | EXP017 46×3=138, 10개 조합 통과; LR 0.0014는 공식 96.5521%에도 Flip 21.69%로 탈락. 후속 Batch128도 22.19%, 공식 하락으로 탈락. |
| MLP Combined | CMB011 base OOF 92.3568%, 480장 추가 92.3307%, 438장 bootstrap CI −0.609~+1.084%p. 반복 개발 데이터; 480장 원본/438장 평가 구분. |
| SVC | Pilot 8000장 vs Full 76800장, 2560 OOF vs 최신 1280 평가 구분. 95.0781% OOF와 94.921875% 최신 수치는 서로 다른 평가. |
| KNN | Normal 일부 결과는 console transcription. Combined 20:80 2403/2560 vs 10:90 2402/2560, 전수 통계적 우위로 확대 해석 금지. 11/30 KNN speed는 optimized backend 비교. |
| HGB | N/C Colab/local 환경 구분, C5 단일 Fold 중단. C6 L2=1: C3 평균 92.63% → C6 평균 93.38% (반올림 CSV 기반), 모든 12 Fold 100회 이상. 진단 Fold 재사용 및 patience 차이 명시. |
| Extra Trees | T02 선정 F1 기준; stage_comparison 오른쪽은 Macro F1. 동일 설정 writer41 −0.9375%p, 다른 3명 개선. 100% train resubstitution은 독립 성능이 아님. |
| 데이터/시험 | 기존 2,560 개발 / 4-writer OOF / 438 사후 평가 / 1,280 최신 개발 / 공식 Validation 19,200 / Original Test 및 교수님 Test 별도. KNN Normal 과거 Original Test 사용 이력 존재. 최신 10개 비교에는 Original/교수님 Test 미사용. |

## 남은 제한
- 438장 raw 원본 미확보, 교수님 Test 미제공, 비공개 모델 및 데이터 GitHub 공개 금지. HGB N1 CM 실행 불일치 원인 미확정.
- 모든 역사적 개별 실험 수치의 전수 대조, 개별 원본 Fig의 디자인 전면 통일, 새 SVG 시각 렌더 검사는 미완료. 원본은 역사 기록으로 보존하며 발표용 대안을 우선 사용한다.
- 최종 팀 보고서 및 발표 PPT 본문은 별도 작업. 새 학습/추론 실험 없음.
