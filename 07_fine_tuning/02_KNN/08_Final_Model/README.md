> **2026-11-30 최종 모델 교체 승인:** SVC Combined = Geometry 5% + SW1.5 (94.921875%, 1215/1280); KNN Combined = PCA160 + selective Adaptive KNN K7 (92.578125%, 1185/1280). 나머지 8개 유지. [현재 선정 Manifest](https://github.com/ryu980920/Machine_Learning/blob/main/07_fine_tuning/05_final_models/CURRENT_FINAL_MODEL_SELECTION.json) · [교체 근거 및 실측 로그](https://github.com/ryu980920/Machine_Learning/tree/main/07_fine_tuning/05_final_models/approved_20261130/EXP-FT-FINAL-APPROVAL-20261130.md) · [신규 추론 코드/Notebook](https://github.com/ryu980920/Machine_Learning/tree/main/07_fine_tuning/05_final_models/approved_20261130). 기존 아래 내용과 수치는 1차/11월 26일의 역사적 자료이며 현재 선정이 아니다.

# KNN 현재 선정: 기존 모델 유지

Accuracy 92.34375%, 공식 18,856/19,200. k=3, Euclidean, distance, 113,920장. SHA-256 ff046fffafc27cf19bb0a3e6a997b55c2af42b9494c556d6851c3ea06a5df6d9. PCA128은 속도 후보일 뿐 미채택.

- [현재 선정 Manifest](CURRENT_FINAL_MODEL_SELECTION.json) · [현재 모델 검증 Notebook](Final_Validation.ipynb)
- [최종 학습·추론 Notebook (별도 통합 코드)](../../../08_consolidated_notebooks/06_Final_Models/Individual/KNN_Combined.ipynb)
- [추론 스크립트](extract_inference.py): `python extract_inference.py --kit <trusted-kit.zip> --model <trusted-KNN.joblib> --model-sha256 ff046fffafc27cf19bb0a3e6a997b55c2af42b9494c556d6851c3ea06a5df6d9 --input <input.npz> --out <new.csv>`

입력 확보: [공통 안내](../../00_Common/README.md). 기존 체크포인트를 Actions artifact에서 받아 해시 대조. 원본 Test 금지.
