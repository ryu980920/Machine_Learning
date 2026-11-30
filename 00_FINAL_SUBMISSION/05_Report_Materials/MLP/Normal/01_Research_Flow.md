# MLP_Normal 보고서 작성 안내

기존 오류/Integrated Gradients 및 입력 민감도 → 크기·중심 정렬 분석 → 크기 Shortcut 기하특징 검증 → 증강비율/획 강도 선택 → 하이퍼파라미터 → EXP017 동결. 실제 단계별 조건은 원본 로그로 확인.

**현재 개발 평가:** 1119/1280, Accuracy 87.4219%, Macro F1 87.5332%. 이 점수는 초기 OOF/공식 Validation과 별도다.

1. [원본 모델별 연구 README](https://github.com/ryu980920/Machine_Learning/blob/464b94ae5350ab4d187713c0581ccb4046933303/05_model_optimize/MLP/Normal/README.md)
2. [실험 로그 원본](https://github.com/ryu980920/Machine_Learning/tree/464b94ae5350ab4d187713c0581ccb4046933303/05_model_optimize/MLP/Normal/logs)
3. [그림·CSV·결과 원본](https://github.com/ryu980920/Machine_Learning/tree/464b94ae5350ab4d187713c0581ccb4046933303/05_model_optimize/MLP/Normal/results)
4. [전체 근거 색인](EVIDENCE_INDEX.csv): 원본 커밋·파일·ZIP 경로를 확인. PDF/PNG/CSV는 원본을 그대로 사용한다.
5. [현재 10모델 비교](../../../04_Final_Evaluation/CURRENT_10_MODEL_COMPARISON.csv)

이 문서는 보고서 본문이 아니라 연구 흐름과 근거 탐색 안내다. 파일명 기반 색인은 모든 결과 수치의 개별 정합성 재검증을 뜻하지 않는다.
