# KNN_Normal 보고서 작성 안내

오류/이웃 분석 → CoM/Bounding Box → K 및 거리 가중치 → 크기/획 증강 및 표적 증강 → Deskew/HOG → frozen recipe.

**현재 개발 평가:** 1161/1280, Accuracy 90.7031%, Macro F1 90.6898%. 이 점수는 초기 OOF/공식 Validation과 별도다.

1. [원본 모델별 연구 README](https://github.com/ryu980920/Machine_Learning/blob/464b94ae5350ab4d187713c0581ccb4046933303/05_model_optimize/KNN/Normal/README.md)
2. [실험 로그 원본](https://github.com/ryu980920/Machine_Learning/tree/464b94ae5350ab4d187713c0581ccb4046933303/05_model_optimize/KNN/Normal/logs)
3. [그림·CSV·결과 원본](https://github.com/ryu980920/Machine_Learning/tree/464b94ae5350ab4d187713c0581ccb4046933303/05_model_optimize/KNN/Normal/results)
4. [전체 근거 색인](EVIDENCE_INDEX.csv): 원본 커밋·파일·ZIP 경로를 확인. PDF/PNG/CSV는 원본을 그대로 사용한다.
5. [현재 10모델 비교](../../../04_Final_Evaluation/CURRENT_10_MODEL_COMPARISON.csv)

이 문서는 보고서 본문이 아니라 연구 흐름과 근거 탐색 안내다. 파일명 기반 색인은 모든 결과 수치의 개별 정합성 재검증을 뜻하지 않는다.
