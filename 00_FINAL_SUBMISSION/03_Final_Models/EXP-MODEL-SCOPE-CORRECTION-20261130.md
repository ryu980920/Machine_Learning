# EXP-MODEL-SCOPE-CORRECTION-20261130

사용자 직접 정정: 팀원 전달 10개 모델은 11/26 frozen 그대로 유지하고 추가 Fine Tuning의 최종 SVC/KNN은 별도 모델 2개로 관리. 이전 11/30 교체 로그 및 11/28 기록은 당시 기록으로 보존. 현재 운영은 이 정정 우선.

| 모델 | 원본 SHA-256 | FT SHA-256 |
|---|---|---|
| SVC Combined | 801e0b242fdd2ae3fd6a3e22e8816fd0f138b61be310513fca7a241a9ed48311 | c0840adebd8a28c33b542f3f55f20619dbf62fbe29422f8d3e26107cc9e34727 |
| KNN Combined | ff046fffafc27cf19bb0a3e6a997b55c2af42b9494c556d6851c3ea06a5df6d9 | bfedb56e194be82c89bf1e60bc19e77914f911724b9254897caa83624390c64f |

원본 11/26 summary.csv 및 fit_manifest 사용. SVC 1199→1215, KNN 1182→1185 (개발 1280장). 신규 학습/독립 Test/바이너리 복원/새 smoke는 하지 않음. 기존 공개 ZIP 및 8+2 내부 ZIP은 과거 스냅샷; 새 SHA에 맞는 원본 두 모델 확보 필요. 공개 가중치 배포 금지.
