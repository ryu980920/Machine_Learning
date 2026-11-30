# 데이터 확보 — 한곳에서 시작

- [데이터셋 Manifest](DATASET_MANIFEST.csv): 6개 기존 공개 NPZ 원본을 Git blob 그대로 복사. 공식 split의 독립 Original Test는 보관만 하며 학습/튜닝에 사용하지 않는다.
- [공식 원본](01_Official/) · [기존 Handmade 41~44](02_Handmade_Training/) · [신규 개발 1280장 안내](03_Handmade_Validation/) · [추가 480장/438장 안내](04_Additional_Experimental/) · [데이터 생성 코드](06_Dataset_Generation/) · [검증 기록](07_Data_Verification/).
- 공개 패키지와 팀 내부 데이터 패키지를 분리한다. 신규 1,280장, 평가 키/개별 예측은 공개 GitHub에 추가하지 않는다. 438장 원본은 이전 ZIP의 raw 접근 오류로 현재 재확보하지 못했다. 교수님 Test는 미제공. 기존 480장과 438장은 동일 데이터가 아니다.
- **정본** 원본 경로와 SHA는 Manifest 참조. 복사한 과거 README의 상대 링크는 원본 위치에서 참조할 것. 개발 전용 source bundle과 original full split을 중복 학습하지 않는다.
