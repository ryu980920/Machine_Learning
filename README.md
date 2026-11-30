# 최종 제출 자료 허브 — 2026-11-30

[**00_FINAL_SUBMISSION — 데이터·코드·10개 모델·최종 평가·보고서 근거 한곳에서 확보**](00_FINAL_SUBMISSION/README.md)

**원본 10개 팀 모델(11/26) 유지 + 별도 최종 Fine Tuning 2개:** SVC Combined 94.921875% / KNN Combined 92.578125%. [FT 전용 경로](00_FINAL_SUBMISSION/03_Final_Models/Fine_Tuning_Final/README.md) · [정정 기록](00_FINAL_SUBMISSION/03_Final_Models/EXP-MODEL-SCOPE-CORRECTION-20261130.md). [현재 최종 비교](00_FINAL_SUBMISSION/04_Final_Evaluation/README.md) · [교체 근거](00_FINAL_SUBMISSION/03_Final_Models/EXP-FT-FINAL-APPROVAL-20261130.md). 팀 내부 모델 바이너리와 비공개 1280장 원본은 공개 업로드하지 않는다. 아래 문서는 이전 날짜의 **연구 이력**이며 최신 선택은 위 허브를 우선한다.

---

# Machine Learning 팀 프로젝트

## 최종 모델 선정 변경 — 2026-11-28 사용자 승인

**SVC Combined 최종 모델을 기존 Baseline에서 Fine-Tuning C2_G2로 변경 확정.** C=2, gamma scale 배수=2, seed=42, 학습 82,080행. 신규 1,280장 개발 평가 Accuracy 94.453125% (1,209/1,280), Macro Precision 94.6050%, Macro F1 94.4137%. 기존 대비 +0.78125%p (+10장). 공식 Validation 19,003/19,200으로 정확도 보호 기준 통과. 동일 환경 추론 10.9942 → 12.7130 ms/image로 권장 속도 기준은 미충족하나 사용자 승인으로 정확도 우선 선정한다. **KNN Combined 및 나머지 8개 모델의 선정은 유지한다.**

- [현재 최종 선정 Manifest](07_fine_tuning/05_final_models/CURRENT_FINAL_MODEL_SELECTION.json) (이전 검토용 Manifest보다 우선)
- [Fine-Tuning 재현 Notebook](07_fine_tuning/Fine_Tuning_Reproduction.ipynb) · [최종 추론 Notebook (C2_G2 기본값)](07_fine_tuning/Final_Inference.ipynb) · [Full SVC 학습 스크립트](07_fine_tuning/run_svc_full.py)
- [C2_G2 실험 설정](07_fine_tuning/02_SVC/full_runs/C2_G2/config.json) · [실험 비교](07_fine_tuning/04_final_comparison/FINAL_REVIEW.md)

11/27의 10개 모델 CSV와 11/28의 기존 검토 기록은 당시 실측 이력으로 보존한다. 이번 변경은 최종 선정 확정이며 공개 바이너리 배포는 아니다. C2_G2 가중치 및 비공개 입력 ZIP은 기존 로컬 검토 패키지에서 확보해야 하며, Notebook의 새 환경 전체 실행은 미검증이다. Original Test 및 교수님 Test는 미사용.

## SVC · KNN Fine-Tuning — 2026-11-28 최초 공개 기록 (선정 변경 전)

상위 두 모델에 대해 기존 체크포인트·1,280장 예측을 재현하고, 오분류 분석 및 단계별 Fine-Tuning을 수행했다. **SVC C2_G2는 정확도 94.453125% (1,209/1,280), 기존 대비 +0.78125%p**로 정확도 우선 검토 후보이다. KNN은 기존 92.34375% (1,182/1,280) 유지; PCA128은 속도 개선 대안으로만 기록했다. SVC 후보의 정식 추론 시간은 동일 환경 재측정에서 약 15.6% 증가해 권장 기준을 초과했고, SW4는 공식 보호 기준을 통과하지 못했다.

- [Fine-Tuning 전체 실험 자료](07_fine_tuning/README.md) · [최종 검토 보고서](07_fine_tuning/04_final_comparison/FINAL_REVIEW.md) · [최종 비교표](07_fine_tuning/04_final_comparison/final_comparison.csv)
- [SVC 실험 보고서](07_fine_tuning/06_reports/SVC_Fine_Tuning_Report.md) · [KNN 실험 보고서](07_fine_tuning/06_reports/KNN_Fine_Tuning_Report.md)
- 이번 1,280장은 Fine-Tuning 개발 자료로 사용했으므로 독립 Test가 아니다. 이번 공개는 실험 결과 및 코드 배포이며 기존 최종 가중치 교체가 아니다. 모든 실험의 Full/Pilot 범위와 미실행 사유, 비공개 입력 및 바이너리 제외 범위를 별도 기록했다.

## 최종 10개 모델 비교 — 2026-11-27 공개

**동결 최적화 조건으로 10/10 재학습 및 신규 Handmade Validation 1,280장 평가 완료.** Combined는 기존 2,560장 전체를 학습에 사용하고 신규 평가 데이터는 학습에 사용하지 않았다. SVC Combined가 Accuracy 93.671875%, Macro Precision 93.95595%, Macro F1 93.64541%로 1위. KNN Normal 학습 최단(29.509 s), MLP Normal 추론 최단(0.3117 ms/image).

- [최종 10개 모델 결과·그래프](06_final_validation/README.md) · [실측 CSV](06_final_validation/results/summary.csv) · [체크포인트 및 평가 Manifest](06_final_validation/results/FINAL_EVALUATION_MANIFEST.json)
- [최종 학습 Actions 10/10 성공](https://github.com/ryu980920/Machine_Learning/actions/runs/45777648203). 학습/추론 시간의 측정 환경은 서로 다르며 각 지표 내에서 통일. Original Test 및 교수님 Test 미사용.
- 기존 아래 MLP 동결 기록은 모델별 연구 이력이며, 이번 단일 모델 10개 평가와 구분한다. 이번 공개는 비교 결과·학습 코드·아티팩트 참조의 배포이며 기존 모델 가중치 교체 또는 전체 팀 제출 모델 확정을 의미하지 않는다.

## 최종 모델 선정 현황 — 2026-11-19

**Combined MLP 최종 선정·설정 동결 완료: 기존 `CMB011/base` 유지.** (256,) / alpha=0.0001 / LR=0.001 / Batch=128 / Early Stopping=False / 공식 학습 30%-Size·28%-Stroke + CoM / 기존 Hand-made Writer 보류 학습. 새로 수집한 7·9·8·B 손글씨 480장은 **최종 Training에서 제외**한다.

- [**Combined 최종 선정 선언·근거**](05_model_optimize/MLP/Combined/logs/EXP-CMB-012_Final_Combined_Model_Freeze_20261119.md) · [**438장 추가 평가 실측**](05_model_optimize/MLP/Combined/logs/학습데이터_추가/EXP-CMB-011_03_External438_and_Selection.md) · [**동결 Manifest·CV 모델 해시**](05_model_optimize/MLP/Combined/results/Final_Model/FINAL_COMBINED_FREEZE.json)
- 근거: CMB011 84모델 비교에서 추가 데이터 세 조건 모두 기존 Writer OOF 개선 실패. 별도 438장에서는 480장 추가 시 +0.2093%p였으나 개발용 반복 자료이고 Bootstrap 95% 구간에 0이 포함돼 최종 교체 근거로 채택하지 않음.
- **동결 범위는 모델 설정·학습 구성·재현 프로토콜**이다. 새로운 단일 최종 추론 가중치·앙상블은 생성/배포하지 않았고, Original Test·교수님 Test는 아직 사용하지 않았다.
- Normal MLP 최종 모델 동결은 [별도 EXP017 기록](05_model_optimize/MLP/Normal/logs/크기편향_원인분석/EXP017_최종모델_선정확정_실험로그_20261119.md)에 따른다.

> 아래 '최신 모델 연구 현황 (2026-11-18)' 및 이후 2026-11-10 단계별 서술은 **작성 당시 연구 이력**이며, 현재 최종 Combined 결정은 위 링크가 우선한다.


2026년 2학기 머신러닝 팀 프로젝트의 계획, 데이터, 실험 및 발표 자료를 관리하는 저장소입니다.

## 프로젝트 개요

숫자 **0–9**와 대문자 **A–F**(총 16개 클래스)를 인식하는 머신러닝 모델을 학습합니다. 기존 **eMNIST** 데이터로 학습한 모델을 직접 만든 손글씨 데이터에 적용하여 성능 차이를 확인하고, 성능 저하 원인을 분석한 뒤 데이터 처리와 모델 학습 방법을 개선합니다.

최종 정확도뿐 아니라 **문제 발견 → 원인 분석 → 해결 방법 시도 → 결과 검증**에 이르는 과정을 기록하는 것이 중요합니다.

## 최신 모델 연구 현황 (2026-11-18)

- **Normal 모델:** 공식 MNIST·EMNIST Training만 학습에 사용.
- **Combined 모델:** 공식 Training에 **작성자 손글씨 학습 데이터**를 추가할 수 있는 모델. 현재 4-Writer CV에서는 Fold별 공식 76,800장과 다른 Writer 3명의 손글씨 1,920장으로 학습하고, 보류 Writer 640장으로 OOF 평가.
- **Combined MLP 개발용 우선 후보:** Size30%-Stroke28%-CoM, 단층 MLP (256,), alpha=1e-4, LR=.001, Early Stopping=False, **Batch 128**. [438장 Batch 후속 비교](05_model_optimize/MLP/Combined/logs/하이퍼파라미터_최적화/EXP-CMB-008_21_Stage6_External438_Followup_Results.md)에서 Batch 128이 우세했지만 기존 S6 안전 가드레일은 통과하지 못했음.
- **추가 전처리:** [EXP-CMB-009 실측](05_model_optimize/MLP/Combined/logs/가설B/EXP-CMB-009_01_Sequential_Preprocessing_Results.md)에서 Local Warp / Rotation / Shear 총 72개 모델을 비교했으나 조합 기준 통과 없음. 기존 전처리 유지.
- **다음 연구:** 오류가 큰 클래스의 실제 손글씨를 학습 데이터로 추가하는 방안은 추후 논의. **이번 기록 반영은 모델 배포/손글씨 데이터 편입/독립 Test 평가를 포함하지 않음.**

## 폴더 안내

| 폴더 | 내용 |
| --- | --- |
| [01_project](01_project/README.md) | 계획, 팀원별 역할, 일정 및 진행 기록 |
| [02_data](02_data/README.md) | eMNIST·손글씨 데이터 제작, 전처리와 검수 기록 |
| [03_experiments](03_experiments/README.md) | 모델 학습·성능 평가·개선 실험 및 시행착오 |
| [04_reports](04_reports/README.md) | 중간 발표, 최종보고서 및 제출 자료 |
| [05_model_optimize](05_model_optimize/README.md) | 5개 모델별 Normal·Combined 독립 최적화, 실험일지·코드·결과 |
| [06_final_validation](06_final_validation/README.md) | 10개 모델 최종 재학습·Validation 결과, 그래프 및 재현 기록 |
| [07_fine_tuning](07_fine_tuning/README.md) | 상위 두 모델 Fine-Tuning 실험별 로그, 비교 결과 및 코드 |

각 폴더는 **개요 → 작업 내용 → 진행 현황 → 결과 및 자료 → 특이사항 및 시행착오 → 향후 계획** 순서로 작성합니다.

## 주요 일정

| 날짜 | 일정 |
| --- | --- |
| 10/25(일) | 팀 수행계획서 제출 |
| 10/26(월) | 수행계획서 발표 일정 확인 필요 |
| 11/1(일) | 개인별 손글씨 데이터셋 640개 제출 |
| 11/8(일) | 중간 발표자료 마감 |
| 11/9(월) | 중간 발표 및 피드백 일정 확인 필요 |
| 12/6(일) | 팀 최종 결과물 제출 |
| 12/7(월) | 최종 발표 |

일정이 바뀌면 이 표와 [01_project](01_project/README.md)의 기록을 함께 갱신합니다.

## 팀 기록 원칙

- 진행 현황은 **날짜 / 담당자 / 작업 내용 / 상태 / 결과물**을 기록합니다. 상태는 **예정 / 진행 중 / 완료 / 보류**로 통일합니다.
- 특이사항이나 시행착오는 **문제 / 원인 / 시도한 방법 / 결과 / 다음 작업 / 관련 자료** 순서로 기록합니다.
- 원인이 확실하지 않으면 추정이라고 표시합니다. 수치가 개선되었다면 이전 값과 변경 후 값을 함께 남깁니다.
- 실패한 시도도 삭제하지 않습니다. 결론과 실제 자료가 연결되도록 파일명이나 링크를 남깁니다.
- 팀원이 수행하지 않은 일을 완료로 표기하거나 측정하지 않은 결과를 작성하지 않습니다.
- 데이터를 공유할 때 개인 식별 정보는 제외하고, 사용 범위와 권한을 확인합니다. 최종 테스트 데이터는 학습·튜닝 데이터와 분리합니다.

## 현재 상태

공식 분할 기반 [데이터 구성 Notebook](02_data/scripts/02_official_split_dataset.ipynb)과 [NPZ 데이터셋](02_data/datasets/MNIST_EMNIST_official_split_112000.npz)을 등록했습니다. [EXP곽001 데이터셋 구성 실험일지](03_experiments/W01_2026-11-02_11-08/logs/EXP곽001_MNIST_EMNIST_데이터셋_구성.md)는 PDF 원문을 Markdown으로 변환했으며, 이전 데이터 버전의 기록임을 표시했습니다.

**Hand-made Grayscale 데이터셋:** [02_data/Hand_made](02_data/Hand_made/)에 41·42·43·44번 **각 640장(총 2,560장)**을 원본 JPG 기반 **0–255 Grayscale NPZ**로 통일했습니다(2026-11-09 기존 Binary 파일 교체). Normal 모델의 Hand-made 평가에 사용하며, 후속 Combined 학습에 일부 편입할 경우 **작성자별 보류 평가셋과 학습셋을 겹치지 않게 분리**합니다. [변환 검증 기록](02_data/Hand_made/GRAYSCALE_VERIFICATION.md) 참조.

## 확정 연구 흐름도 — 2026-11-10

```mermaid
flowchart TD
    A["기존 Hand-made 2,560장 오류·데이터 특성 분석"] --> B["전처리·증강 및 학습 데이터 개선"]
    B --> N["Normal 모델 독립 최적화"]
    B --> C["Combined 모델 독립 최적화"]
    N --> D["Normal / Combined 최적 모델 2개 선정 및 설정 고정"]
    C --> D
    D --> E["Original Test 16,000장 평가<br/>MNIST 10,000 + EMNIST A–F 6,000"]
    E --> F["교수님 1차 Hand-made Test 평가<br/>우선 독립 Test로 사용"]
    F --> G{"1차 성능이 만족스러운가?"}
    G -->|예| H["현재 모델·평가 결과로 보고서 제출"]
    G -->|아니오| I["1차 데이터를 Validation으로 전환<br/>오류 분석·전처리·모델 보완"]
    I --> J["Normal / Combined 모델 필요 시 재최적화<br/>설정 다시 고정"]
    J --> K["교수님 2차 Hand-made 최종 Test<br/>단 한 번 평가"]
    K --> L["최종 결과 보고 및 종료"]
```

**교수님 최신 직접 답변:** Original Test는 이 팀의 공식 구성 기준 **MNIST 10,000장 + EMNIST A–F 6,000장 = 16,000장**으로 사용한다(사용자 확인). **1차 Hand-made는 첫 평가 후 Validation으로 전환 가능**, **2차는 최종 Test로 1회만 사용**한다. Normal과 Combined는 **각각 별도로 최적 모델을 선정**하며 같은 알고리즘일 필요가 없다.

**팀 채택 운영안:** 두 모델을 먼저 선정·고정하고 Original Test 16,000장 → 교수님 1차 Hand-made Test 순서로 평가한다. **1차 성능이 충분하면 그대로 보고서 작성·제출**, 부족할 때에만 1차를 *개발용 Validation*으로 전환해 개선하고 2차에서 한 번 최종 평가한다. 이는 팀이 선택한 1차 활용 전략이며 교수님 답변 자체가 모든 경우의 2차 생략을 명시한 것은 아니다.

**독립성:** 1차를 Validation으로 활용하기 시작하면 수정된 모델에 대한 1차 점수는 독립 Test가 아니다. 2차는 결과 확인 후 다시 튜닝하지 않는다. Original Test도 모델을 선택·튜닝하는 데이터로 사용하지 않고, 모델 버전별 평가 결과를 명확히 기록한다. 자동 입력 Pipeline은 각 평가 전에 고정한 설정으로 실행한다.

**현재 실제 완료:** W02 실험 1(13개 후보 중 5개 선정), 실험 2(공식 Train 76,800 / Validation 19,200으로 Normal Baseline 평가), 실험 3(기존 Hand-made 2,560장 성능·방향·Grayscale 오류 분석). **Normal/Combined의 독립 최적화 및 외부 Test는 아직 미실시**다.

- [흐름도와 조건별 상세 설명](01_project/RESEARCH_FLOW.md) · [전체 연구계획](01_project/RESEARCH_PLAN.md) · [의사결정 이력](01_project/DECISION_LOG.md).
- [Hand-made 분할·그룹 CV 및 Test 정책](02_data/HANDMADE_SPLIT_PLAN.md) · [후속 W02 실험 순서](03_experiments/W02_2026-11-09_11-15/README.md).
- 기존 2,560장의 오류 분석은 개발에 활용 가능하다. 신규 작성자 Validation 수집과 추가 손글씨 학습 데이터 수집도 가능하다. **팀원별 상세 업무 배정은 팀장이 직접 작성한다.**
- [학습 전 모델 5개 실행 안내](03_experiments/model_optimization/README.md): 현재 Combined와 자동 Pipeline/그룹 CV는 미구현이며 계획을 완료로 표기하지 않는다.

---

## 팀원별 담당 모델 — 2026-11-22 최신 확정

| 팀원 | 담당 모델 |
| --- | --- |
| 유용성 | **MLP** (Normal / Combined) |
| 곽지호 | **KNN + SVC** |
| 김다연 | **HistGD** (HistGradientBoosting, 저장소 `HGB` 폴더) |
| 이선형 | **Extra Trees** |

- [**역할 분담 및 팀 통합 체크리스트**](01_project/TEAM_ROLES_20261122.md)
- [**MLP Normal 최적화 보고서 핵심 요약**](04_reports/MLP_Normal_Optimization_Review_20261122.md)
- [**MLP Combined 최적화 보고서 핵심 요약**](04_reports/MLP_Combined_Optimization_Review_20261122.md)

기존 문서의 “팀원 배정 예정/미정” 표기는 작성 당시 기록이며, **현재 역할은 위 2026-11-22 확정표가 우선**한다. 두 연구요약은 첨부 원본 PDF 전체를 대체하는 문서가 아니며, 원본 PDF의 GitHub 업로드 상태를 뜻하지 않는다.

