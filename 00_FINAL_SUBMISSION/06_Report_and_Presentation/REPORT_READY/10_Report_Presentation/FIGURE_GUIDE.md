# Fig 사용 가이드 — 원본 PNG 22개 실제 열람

본문/부록 분류는 보고서·발표 편의에 따른 제안이다. 모든 원본 유지. 축·평가셋·실험 버전을 함께 표기한다.

| 모델 | 원본 Fig | 권장 | 주의·캡션 | 근거 |
|---|---|---|---|---|
| MLP/Normal | [MLP_Pixcel_Attribution_6_examples.png](../03_MLP/Normal/originals/results/Pixcel_Attribution/MLP_Pixcel_Attribution_6_examples.png) | 부록 | IG 예시 6개; 선택 사례이며 인과 증명 아님 | 초기 귀인 로그 원본 |
| MLP/Normal | [accuracy_comparison.png](../03_MLP/Normal/originals/results/Automatic_Centering/accuracy_comparison.png) | 본문 | CoM 77.11% vs Normal 62.85%, BB 61.60%; 기존 2560장 | four_way_summary.csv는 Normal/CoM 4방향만, BB 및 official 수치는 원본 EXP004 로그 필요 |
| MLP/Normal | [EXP021_3Seed_Mean_Learning_Curve_ES.png](../03_MLP/Normal/originals/results/%ED%81%AC%EA%B8%B0%ED%8E%B8%ED%96%A5_%EC%9B%90%EC%9D%B8%EB%B6%84%EC%84%9D/EXP%EC%9C%A0021_EarlyStopping_LearningCurve/EXP021_3Seed_Mean_Learning_Curve_ES.png) | 부록 | Early Stopping ON의 공통 epoch; 학습 loss에는 L2 포함, validation은 CE | EXP021_epochwise_3seed_learning_curves.csv |
| MLP/Combined | [comparison.png](../03_MLP/Combined/originals/results/Balanced_Scale_Stroke/full_comparison/comparison.png) | 본문 | CMB005 0~30%의 10조건만 표시; 전체 31조건 최종 결과 아님 | comparison.csv |
| KNN/Normal | [01_handmade_confusion_counts.png](../05_KNN/Normal/originals/results/EXP002_handmade_baseline/figures/01_handmade_confusion_counts.png) | 본문 | 초기 Hand-made count CM; 표시되지 않은 셀은 0이라고 단정 금지 | EXP002 원본 CM/로그 |
| KNN/Normal | [01_optimization_trajectory.png](../05_KNN/Normal/originals/results/summary/figures/01_optimization_trajectory.png) | 본문 | 선정 경로 요약; 탈락 실험은 별도 표 | all_experiments_console_metrics.csv (콘솔 전사) |
| KNN/Normal | [EXP013_candidate_accuracy.png](../05_KNN/Normal/originals/results/summary/figures/EXP013_candidate_accuracy.png) | 부록 | 범례가 막대 상부와 겹침; 정량 비교는 새 SVG 우선 | all_experiments_console_metrics.csv |
| KNN/Normal | [EXP014_candidate_accuracy.png](../05_KNN/Normal/originals/results/summary/figures/EXP014_candidate_accuracy.png) | 부록 | 범례 겹침; 새 SVG 우선 | all_experiments_console_metrics.csv |
| KNN/Combined | [combined_optimization_accuracy.png](../05_KNN/Combined/originals/figures/combined_optimization_accuracy.png) | 본문 | CMB001→002는 여러 요소 변경; 손글씨 추가 효과 단독 추정 금지; y축 65% 시작 | Combined 종합 로그 |
| KNN/Combined | [cmb005_feature_mix.png](../05_KNN/Combined/originals/figures/cmb005_feature_mix.png) | 부록 | 축 92.5% 시작, 20:80의 +1장 차이를 과장하지 말 것 | candidate_results.csv |
| HGB/Normal | [fig1_acc.png](../06_HistGD/Normal/originals/results/figures/fig1_acc.png) | 부록 | Colab 단계 N1/2/3/5/6, 4개 계열 및 범례가 막대와 겹침; aggregate 수치는 CSV 우선 | HGB_Normal_results.csv |
| HGB/Normal | [cm_N1.png](../06_HistGD/Normal/originals/results/figures/cm_N1.png) | 보류 | N1 CM의 D→0 43.8%, B→8 44.4%는 각 160장 가정 시 70/71건; 요약 CSV 73/75건과 불일치. 동일 실행 확인 전 정량 인용 금지 | HGB_Normal_results.csv |
| HGB/Normal | [fig_lc_n9.png](../06_HistGD/Normal/originals/results/figures/fig_lc_n9.png) | 본문 | N9 반복수에 따른 loss/accuracy, 학습 데이터 일부 loss와 내부 10% loss 구분 | lc_n9.csv |
| HGB/Combined | [fig4_writers.png](../06_HistGD/Combined/originals/results/figures/fig4_writers.png) | 본문 | N3/C1 작성자별 대조; writer41 악화 포함; 최종 C6 비교 아님 | HGB_Normal_results.csv + HGB_Combined_results.csv |
| HGB/Combined | [fig_leaf.png](../06_HistGD/Combined/originals/results/figures/fig_leaf.png) | 본문 | 잎 값 및 검증 loss 폭발 사례, 진단한 seed43/writer41 Fold 재사용, patience도 다름; 단일 원인 인과 단정 금지 | PREREG_L2.md |
| HGB/Combined | [fig_lc_c6.png](../06_HistGD/Combined/originals/results/figures/fig_lc_c6.png) | 부록 | C6 curve 보류 writer44 640장; 전체 OOF 아님 | lc_c6.csv |
| Extra_Trees/Normal | [stage_comparison.png](../07_Extra_Trees/Normal/originals/results/stage_comparison.png) | 본문 | 공식 Accuracy 자격선 및 Hand-made Macro F1 (Accuracy 아님) | experiment_summary.csv |
| Extra_Trees/Normal | [confusion_matrices.png](../07_Extra_Trees/Normal/originals/results/confusion_matrices.png) | 부록 | row share CM, baseline/selected/official 분리; 수치 필요 시 원본 confusion_matrices.csv | 원본 results/confusion_matrices.csv |
| Extra_Trees/Normal | [learning_curve.png](../07_Extra_Trees/Normal/originals/results/learning_curve.png) | 부록 | training resubstitution과 validation 분리, 축 86% 시작 | learning_curve.csv |
| Extra_Trees/Combined | [stage_comparison.png](../07_Extra_Trees/Combined/originals/results/stage_comparison.png) | 본문 | 공식 Accuracy 자격선 및 Hand-made Macro F1 (Accuracy 아님) | experiment_summary.csv |
| Extra_Trees/Combined | [matched_writers.png](../07_Extra_Trees/Combined/originals/results/matched_writers.png) | 본문 | 동일 설정 writer별 매칭: 41 악화, 42/43/44 개선 | matched_writers.csv |
| Extra_Trees/Combined | [learning_curve.png](../07_Extra_Trees/Combined/originals/results/learning_curve.png) | 부록 | training resubstitution; Hand-made는 비단조, 전체 1280장 비교 아님 | learning_curve.csv |

## 발표용 새 그래프 (CSV 재구성)

- [SVC Normal C/gamma](../04_SVC/Normal/presentation/c_gamma.svg) — [실험 CSV](../04_SVC/Normal/originals/results/EXP_006_SVC_Normal_C_Gamma_SAFE_PILOT_train8000/comparison.csv), Pilot 8,000장.
- [SVC Combined 증강·표적 증강](../04_SVC/Combined/presentation/augmentation.svg) — [증강 CSV](../04_SVC/Combined/originals/results/EXP_CMB_004_SVC_Combined_Error_Analysis/augmentation_comparison.csv) · [표적 증강 Fold](../04_SVC/Combined/originals/results/EXP_CMB_005_SVC_Targeted_DB_Augmentation/extra_20_fold_results.csv), 기존 2,560장 OOF.
- [KNN Normal EXP013](../05_KNN/Normal/presentation/exp013.svg) · [EXP014](../05_KNN/Normal/presentation/exp014.svg) — [전사 CSV](../05_KNN/Normal/originals/results/summary/all_experiments_console_metrics.csv).
- [최신 10개 모델 비교](../09_Final_Comparison/README.md) · [최신 Fine-Tuning](../08_Fine_Tuning/README.md).

원본 Fig는 별도 수정하지 않았다. 새 SVG는 본문용 대안으로 생성했다. 신규 SVG의 렌더링 스크린샷 검증은 별도이며, 값은 출처 CSV에서 직접 읽는다.
