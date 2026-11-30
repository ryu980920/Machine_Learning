> **2026-11-30 최종 모델 교체 승인:** SVC Combined = Geometry 5% + SW1.5 (94.921875%, 1215/1280); KNN Combined = PCA160 + selective Adaptive KNN K7 (92.578125%, 1185/1280). 나머지 8개 유지. [현재 선정 Manifest](https://github.com/ryu980920/Machine_Learning/blob/main/07_fine_tuning/05_final_models/CURRENT_FINAL_MODEL_SELECTION.json) · [교체 근거 및 실측 로그](https://github.com/ryu980920/Machine_Learning/tree/main/07_fine_tuning/05_final_models/approved_20261130/EXP-FT-FINAL-APPROVAL-20261130.md) · [신규 추론 코드/Notebook](https://github.com/ryu980920/Machine_Learning/tree/main/07_fine_tuning/05_final_models/approved_20261130). 기존 아래 내용과 수치는 1차/11월 26일의 역사적 자료이며 현재 선정이 아니다.

# 연구 목적별 통합 Notebook

기존 180개 원본 코드의 주제별 55개 Notebook과 최종 모델별 10개 학습·추론 Notebook. 원본 경로/커밋/해시 및 로그 유지. 2차 Fine-Tuning 제외.

[전체 매핑](EXPERIMENT_MAPPING.csv) · [정적 검사](VALIDATION_REPORT.json)

## 사용 순서
1. 연구 목적 Notebook을 선택한다. 원본 코드를 `%%archive_source` 셀로 확인한다. Run All은 등록만 하며 실제 학습하지 않는다.
2. 해당 원본의 고정 커밋 checkout과 승인된 데이터, 원본 CLI 인자를 준비한다. `WORKTREE`, `LOG_DIR`, `RUN_PLAN`을 설정하고 실행을 명시적으로 승인한다.
3. 각 실험은 독립 subprocess로 실행하고 외부 로그를 남긴다. 기존 실험 자료와 새 결과를 구분한다.
4. 최종 모델 Notebook은 `06_Final_Models/Individual/`에서 선택. 기존 private kit 및 원본 가중치 필요. SVC Combined는 C2_G2, KNN Combined는 기존 baseline.

공통 실행 제어만 통합했고, 실험별 함수는 결과 동등성이 검증되지 않은 상태에서 합치지 않았다. 180개 원본의 코드 본문을 포함한다. 176개 원본의 로컬 정적 검사와 추가 4개 원본의 고정 Git blob 해시 대조를 완료했다. 전체 학습/추론 재실행은 미완료.

## Notebook 목록
- [00_common/01_Dataset_Preparation.ipynb](00_common/01_Dataset_Preparation.ipynb)
- [00_common/02_Initial_Model_Screening.ipynb](00_common/02_Initial_Model_Screening.ipynb)
- [00_common/03_Initial_Baselines.ipynb](00_common/03_Initial_Baselines.ipynb)
- [00_common/04_Initial_Handmade_Diagnostics.ipynb](00_common/04_Initial_Handmade_Diagnostics.ipynb)
- [01_MLP/Combined/01_Baseline_and_Writer_CV.ipynb](01_MLP/Combined/01_Baseline_and_Writer_CV.ipynb)
- [01_MLP/Combined/02_Error_and_Input_Diagnostics.ipynb](01_MLP/Combined/02_Error_and_Input_Diagnostics.ipynb)
- [01_MLP/Combined/03_CoM_and_Geometry_Normalization.ipynb](01_MLP/Combined/03_CoM_and_Geometry_Normalization.ipynb)
- [01_MLP/Combined/04_Size_Stroke_Augmentation.ipynb](01_MLP/Combined/04_Size_Stroke_Augmentation.ipynb)
- [01_MLP/Combined/05_Hidden_Layer_Optimization.ipynb](01_MLP/Combined/05_Hidden_Layer_Optimization.ipynb)
- [01_MLP/Combined/06_L2_Regularization.ipynb](01_MLP/Combined/06_L2_Regularization.ipynb)
- [01_MLP/Combined/07_Learning_Rate_and_Early_Stopping.ipynb](01_MLP/Combined/07_Learning_Rate_and_Early_Stopping.ipynb)
- [01_MLP/Combined/08_Learning_Curves.ipynb](01_MLP/Combined/08_Learning_Curves.ipynb)
- [01_MLP/Combined/09_Batch_Size.ipynb](01_MLP/Combined/09_Batch_Size.ipynb)
- [01_MLP/Combined/10_Additional_Preprocessing.ipynb](01_MLP/Combined/10_Additional_Preprocessing.ipynb)
- [01_MLP/Combined/11_Training_Data_Optimization.ipynb](01_MLP/Combined/11_Training_Data_Optimization.ipynb)
- [01_MLP/Normal/01_Error_and_Input_Diagnostics.ipynb](01_MLP/Normal/01_Error_and_Input_Diagnostics.ipynb)
- [01_MLP/Normal/02_CoM_and_Bounding_Box.ipynb](01_MLP/Normal/02_CoM_and_Bounding_Box.ipynb)
- [01_MLP/Normal/03_Size_and_Stroke_Experiments.ipynb](01_MLP/Normal/03_Size_and_Stroke_Experiments.ipynb)
- [01_MLP/Normal/04_Geometry_Shortcut_Diagnosis.ipynb](01_MLP/Normal/04_Geometry_Shortcut_Diagnosis.ipynb)
- [01_MLP/Normal/05_Balanced_Augmentation_Optimization.ipynb](01_MLP/Normal/05_Balanced_Augmentation_Optimization.ipynb)
- [01_MLP/Normal/06_Hyperparameter_Optimization.ipynb](01_MLP/Normal/06_Hyperparameter_Optimization.ipynb)
- [01_MLP/Normal/07_Model_Freeze_and_Validation.ipynb](01_MLP/Normal/07_Model_Freeze_and_Validation.ipynb)
- [01_MLP/Normal/08_Additional_Preprocessing.ipynb](01_MLP/Normal/08_Additional_Preprocessing.ipynb)
- [01_MLP/Normal/09_Monitored_Training.ipynb](01_MLP/Normal/09_Monitored_Training.ipynb)
- [02_SVC/Combined/01_Baseline_and_Feature_Comparison.ipynb](02_SVC/Combined/01_Baseline_and_Feature_Comparison.ipynb)
- [02_SVC/Combined/02_Handmade_Augmentation_and_Error_Analysis.ipynb](02_SVC/Combined/02_Handmade_Augmentation_and_Error_Analysis.ipynb)
- [02_SVC/Normal/01_Baseline_and_Error_Analysis.ipynb](02_SVC/Normal/01_Baseline_and_Error_Analysis.ipynb)
- [02_SVC/Normal/02_CoM.ipynb](02_SVC/Normal/02_CoM.ipynb)
- [02_SVC/Normal/03_Deskew_and_HOG.ipynb](02_SVC/Normal/03_Deskew_and_HOG.ipynb)
- [02_SVC/Normal/04_C_Gamma_and_Full_Validation.ipynb](02_SVC/Normal/04_C_Gamma_and_Full_Validation.ipynb)
- [03_KNN/Combined/01_Baseline_and_Optimized_Pipeline.ipynb](03_KNN/Combined/01_Baseline_and_Optimized_Pipeline.ipynb)
- [03_KNN/Combined/02_Handmade_Augmentation_and_Replication.ipynb](03_KNN/Combined/02_Handmade_Augmentation_and_Replication.ipynb)
- [03_KNN/Combined/03_Pixel_HOG_Mix_Ratio.ipynb](03_KNN/Combined/03_Pixel_HOG_Mix_Ratio.ipynb)
- [03_KNN/Normal/01_Baseline_and_Neighbor_Analysis.ipynb](03_KNN/Normal/01_Baseline_and_Neighbor_Analysis.ipynb)
- [03_KNN/Normal/02_CoM_and_Bounding_Box.ipynb](03_KNN/Normal/02_CoM_and_Bounding_Box.ipynb)
- [03_KNN/Normal/03_K_and_Distance_Weights.ipynb](03_KNN/Normal/03_K_and_Distance_Weights.ipynb)
- [03_KNN/Normal/04_Size_Stroke_and_Targeted_Augmentation.ipynb](03_KNN/Normal/04_Size_Stroke_and_Targeted_Augmentation.ipynb)
- [03_KNN/Normal/05_Deskew_and_HOG.ipynb](03_KNN/Normal/05_Deskew_and_HOG.ipynb)
- [03_KNN/Normal/06_Final_Recipe.ipynb](03_KNN/Normal/06_Final_Recipe.ipynb)
- [04_HGB/Combined/01_Baseline_and_Feature_Comparison.ipynb](04_HGB/Combined/01_Baseline_and_Feature_Comparison.ipynb)
- [04_HGB/Combined/02_Handmade_Augmentation.ipynb](04_HGB/Combined/02_Handmade_Augmentation.ipynb)
- [04_HGB/Combined/03_Instability_and_Regularization.ipynb](04_HGB/Combined/03_Instability_and_Regularization.ipynb)
- [04_HGB/Combined/04_Learning_Curves_and_Confusion_Matrix.ipynb](04_HGB/Combined/04_Learning_Curves_and_Confusion_Matrix.ipynb)
- [04_HGB/Normal/01_Baseline_CoM_and_Augmentation.ipynb](04_HGB/Normal/01_Baseline_CoM_and_Augmentation.ipynb)
- [04_HGB/Normal/02_Error_and_Instability_Diagnostics.ipynb](04_HGB/Normal/02_Error_and_Instability_Diagnostics.ipynb)
- [04_HGB/Normal/03_Feature_Extraction.ipynb](04_HGB/Normal/03_Feature_Extraction.ipynb)
- [04_HGB/Normal/04_Regularization_and_Hyperparameters.ipynb](04_HGB/Normal/04_Regularization_and_Hyperparameters.ipynb)
- [04_HGB/Normal/05_Learning_Curves.ipynb](04_HGB/Normal/05_Learning_Curves.ipynb)
- [05_Extra_Trees/Combined/01_Combined_Experiments_and_Controls.ipynb](05_Extra_Trees/Combined/01_Combined_Experiments_and_Controls.ipynb)
- [05_Extra_Trees/Normal/01_Preprocessing_Features_and_Tuning.ipynb](05_Extra_Trees/Normal/01_Preprocessing_Features_and_Tuning.ipynb)
- [05_Extra_Trees/Normal/02_Results_and_Final_Fit.ipynb](05_Extra_Trees/Normal/02_Results_and_Final_Fit.ipynb)
- [06_Final_Models/01_Original_10_Model_Training.ipynb](06_Final_Models/01_Original_10_Model_Training.ipynb)
- [06_Final_Models/02_Final_Inference.ipynb](06_Final_Models/02_Final_Inference.ipynb)
- [06_Final_Models/Individual/ExtraTrees_Combined.ipynb](06_Final_Models/Individual/ExtraTrees_Combined.ipynb)
- [06_Final_Models/Individual/ExtraTrees_Normal.ipynb](06_Final_Models/Individual/ExtraTrees_Normal.ipynb)
- [06_Final_Models/Individual/HGB_Combined.ipynb](06_Final_Models/Individual/HGB_Combined.ipynb)
- [06_Final_Models/Individual/HGB_Normal.ipynb](06_Final_Models/Individual/HGB_Normal.ipynb)
- [06_Final_Models/Individual/KNN_Combined.ipynb](06_Final_Models/Individual/KNN_Combined.ipynb)
- [06_Final_Models/Individual/KNN_Normal.ipynb](06_Final_Models/Individual/KNN_Normal.ipynb)
- [06_Final_Models/Individual/MLP_Combined.ipynb](06_Final_Models/Individual/MLP_Combined.ipynb)
- [06_Final_Models/Individual/MLP_Normal.ipynb](06_Final_Models/Individual/MLP_Normal.ipynb)
- [06_Final_Models/Individual/SVC_Combined.ipynb](06_Final_Models/Individual/SVC_Combined.ipynb)
- [06_Final_Models/Individual/SVC_Normal.ipynb](06_Final_Models/Individual/SVC_Normal.ipynb)
- [07_First_Fine_Tuning/01_Experiment_Reproduction.ipynb](07_First_Fine_Tuning/01_Experiment_Reproduction.ipynb)
- [07_First_Fine_Tuning/02_SVC_Full_Training.ipynb](07_First_Fine_Tuning/02_SVC_Full_Training.ipynb)
