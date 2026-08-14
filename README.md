마지막승부 - AI Agent 다음 행동 예측 모델

프로젝트 소개

AI Agent가 세션 내에서 작업을 수행하는 과정에서 다음에 어떤 행동(Action)을 할지 예측하는 다중 분류 모델을 개발한 프로젝트입니다.

각 샘플의 세션 히스토리와 현재 사용자 발화, 세션 정보를 활용하여 총 14개의 행동 클래스 중 하나를 예측합니다.

대회 정보

* 대회: 2026 디지털경진대회
* 부문: AI
* 팀명: 마지막승부
* 프로젝트 주제: AI Agent의 다음 행동(Action) 예측 분류 모델

주요 내용

* 세션 히스토리와 현재 사용자 발화를 활용한 다음 행동 예측
* 총 14개 행동 클래스 분류
* 행동 이력, 파일 경로, 파일명, 확장자 등의 정보를 활용한 특징 구성
* TF-IDF와 정형 특징을 활용한 LightGBM 기반 베이스라인 구성
* klue/roberta-large 기반 텍스트 모델과 정형 특징을 결합한 하이브리드 모델 학습
* 14개 행동 클래스와 4개 행동 그룹을 함께 예측하는 멀티태스크 구조 적용
* 검증 데이터를 활용한 클래스별 예측 보정
* 세션 내 행동 순서를 반영한 Viterbi 기반 후처리 적용
* 학습 및 추론 과정을 자동으로 실행할 수 있는 파이프라인 구성
* 최종 모델을 제출용 형태로 자동 패키징

사용 기술

* Python 3.11
* PyTorch 2.7.1
* Transformers 4.46.3
* klue/roberta-large
* scikit-learn 1.8.0
* LightGBM
* NumPy
* SciPy
* joblib

프로젝트 구조

.
├── check_env.py
├── train_stage1_lgbm.py
├── train_and_pack.py
├── common_v2.py
├── run_all.py
├── install_env.ps1
└── requirements_local.txt

파일 설명

check_env.py

학습 전에 Python, PyTorch, Transformers 등의 실행 환경과 GPU 사용 가능 여부를 확인하고, data/ 폴더의 필수 파일 및 데이터 형식을 점검합니다.

train_stage1_lgbm.py

TF-IDF와 정형 특징을 활용하여 LightGBM 기반의 1차 모델을 학습합니다. 이후 모델 학습에 사용할 데이터와 피처가 정상적으로 구성되는지 확인하는 용도로 사용합니다.

train_and_pack.py

klue/roberta-large 기반 텍스트 인코더와 정형 특징을 결합한 하이브리드 모델을 학습합니다. 14개 행동 클래스와 4개 행동 그룹을 함께 예측하는 구조를 사용하며, 검증 결과를 활용한 예측 보정과 세션 단위 Viterbi 후처리를 적용합니다.

학습이 완료되면 모델과 토크나이저를 저장하고 제출에 필요한 파일을 자동으로 생성 및 압축합니다.

common_v2.py

텍스트 및 정형 특징 생성, 모델 구성, 데이터 처리, 세션 기반 후처리 등에 사용하는 공용 모듈입니다.

run_all.py

환경 확인부터 1차 LightGBM 학습, 2차 모델 학습 및 제출 패키징까지 전체 과정을 순서대로 실행합니다.

install_env.ps1

Windows 환경에서 Python 3.11 가상환경을 구성하고 필요한 패키지를 설치한 후 실행 환경을 확인합니다.

requirements_local.txt

로컬 개발 환경에서 사용하는 Python 패키지와 버전 정보를 정리한 파일입니다.

실행 방법

실행에 필요한 학습 및 테스트 데이터는 저장소에 포함되어 있지 않으며 별도로 준비해야 합니다.

필요한 데이터 예시:

data/
├── train.jsonl
├── train_labels.csv
├── test.jsonl
└── sample_submission.csv

Windows 환경에서는 다음과 같이 실행할 수 있습니다.

# 실행 환경 구성 및 확인
.\install_env.ps1
# 전체 파이프라인 실행
python run_all.py
# 1차 LightGBM 학습을 건너뛰고 2차 모델만 실행
python run_all.py --skip-stage1
# 1차 학습의 빠른 동작 확인
python run_all.py --fast-stage1

각 단계는 개별적으로 실행할 수도 있습니다.

python check_env.py
python train_stage1_lgbm.py
python train_and_pack.py

학습 및 패키징이 완료되면 학습된 모델과 제출용 파일이 생성됩니다.

팀원

* 팀장: 황예지
* 팀원: 나호정
* 팀원: 김윤식
