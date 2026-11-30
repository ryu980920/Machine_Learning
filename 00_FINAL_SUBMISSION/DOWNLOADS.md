> **범위 정정:** 아래 ZIP 및 해시는 과거 8+2 구성이다. 새 10+2 ZIP은 아직 생성하지 않았다. [원본 Manifest](03_Final_Models/MODEL_MANIFEST.json) · [FT 별도 경로](03_Final_Models/Fine_Tuning_Final/README.md).

# 최종 제출 ZIP 및 검증 결과

[패키징 Actions 실행 #46343247597 — 성공](https://github.com/ryu980920/Machine_Learning/actions/runs/46343247597) · [검증 JSON](PACKAGING_VERIFICATION.json)

| 공개 ZIP | 항목 수 | 용량 | 다운로드 |
|---|---:|---:|---|
| 01_Datasets_PUBLIC.zip | 19 | 24.2 MB | [Actions artifact](https://github.com/ryu980920/Machine_Learning/actions/runs/46343247597/artifacts/15342897186) |
| 02_Research_Notebooks.zip | 560 | 3.2 MB | [Actions artifact](https://github.com/ryu980920/Machine_Learning/actions/runs/46343247597/artifacts/15343166512) |
| 03_Final_Models_CODE_ONLY.zip | 207 | 0.7 MB | [Actions artifact](https://github.com/ryu980920/Machine_Learning/actions/runs/46343247597/artifacts/15343146519) |
| 04_Report_Materials.zip | 4219 | 91.5 MB | [Actions artifact](https://github.com/ryu980920/Machine_Learning/actions/runs/46343247597/artifacts/15342847387) |
| 05_Experiment_Archive.zip | 5020 | 199.3 MB | [Actions artifact](https://github.com/ryu980920/Machine_Learning/actions/runs/46343247597/artifacts/15343401028) |

Actions artifact 보존 기간은 2026-12-30 UTC까지. GitHub에 재생성 스크립트와 원본 커밋이 남아 있으며 이후 재실행 가능.

## 팀 내부 전용

- 01_Datasets_TEAM_ONLY.zip: 공개 원본 6개 + 검증된 비공개 1280장 + audited development source bundle. 28개 항목. SHA-256 a236dc3a63d119991ef3e5a3a4f83845a8e8c519216a96c6ffd4247714ec9b0d.
- 03_Final_Models_TEAM_ONLY.zip: 10개 승인 가중치 + frozen code + Notebook + SHA manifest. 210개 항목, 456070820 bytes. SHA-256 758b6229a6b09b60418e7be6c4c2a1bf5d946e9d979edce7c744913a75be2c92. 단일 전달 용량 제한으로 검증된 6개 분할 파일 및 join_model_parts.py, parts_manifest.json으로 전달. 이 자료는 공개 GitHub에 업로드하지 않는다.
- 438장 raw 원본은 과거 파일의 raw 접근 권한 오류로 미확보. 교수님 Test 미제공. 최종 팀 보고서 및 발표자료 자체는 미확정. 이전 결과/원본을 보존하며 해당 공백을 임의 데이터로 채우지 않는다.

새로운 전체 학습이나 독립 Test는 수행하지 않았다. 10개 승인 가중치와 세 장의 합성 이미지 smoke 확인, 기존 공개 원본의 해시 검증 및 ZIP 무결성 검사를 완료했다.
