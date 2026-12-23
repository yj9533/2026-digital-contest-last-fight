# 마지막승부 - AI Agent 다음 행동 예측 모델

> 2026 디지털경진대회 AI 부문 · 팀 프로젝트  
> 내 역할: 팀장 · 기획서 작성 · 코드 저장소 운영  
> 기술: Python · LightGBM · klue/roberta-large · PyTorch

## 1. 프로젝트 개요 (Overview)

AI Agent가 세션 내에서 작업을 수행하는 과정에서 **다음에 어떤 행동(Action)을 수행할지 예측하는 다중 분류 모델**입니다.

사용자의 현재 발화와 이전 행동 이력, 파일 관련 정보 등의 데이터를 활용하여 총 **14개의 행동 클래스** 중 다음 행동을 예측합니다.

또한 14개의 행동을 `EXPLORE`, `MODIFY`, `EXEC`, `TALK`의 4개 그룹으로 구분하여 모델 학습에 함께 활용했습니다.

---

## 2. 주요 기능 (Features)

- **다음 행동 예측**: AI Agent의 현재 상황을 바탕으로 다음에 수행할 행동을 예측합니다.
- **14개 행동 클래스 분류**: `read_file`, `grep_search`, `list_directory`, `glob_pattern` 등 총 14개의 행동을 분류합니다.
- **행동 그룹 활용**: 14개 행동을 `EXPLORE`, `MODIFY`, `EXEC`, `TALK`의 4개 그룹으로 구분하여 학습에 활용합니다.
- **텍스트 및 정형 특징 활용**: 현재 사용자 발화와 행동 이력뿐만 아니라 파일 경로, 파일명, 확장자 등의 정보를 활용합니다.
- **LightGBM 베이스라인**: TF-IDF와 정형 특징을 활용하여 1차 베이스라인 모델을 구성합니다.
- **하이브리드 딥러닝 모델**: `klue/roberta-large` 기반 텍스트 인코더와 정형 특징을 결합한 모델을 학습합니다.
- **멀티태스크 학습**: 14개 행동 클래스와 4개 행동 그룹을 함께 예측하도록 구성합니다.
- **예측 보정**: 검증 데이터를 활용하여 클래스별 예측 보정을 적용합니다.
- **Viterbi 후처리**: 같은 세션 내 행동의 순서를 고려하여 예측 결과를 보정합니다.
- **자동화된 학습 파이프라인**: 환경 확인부터 1차 학습, 최종 모델 학습 및 제출 패키징까지의 과정을 자동화했습니다.

---

## 3. 행동 클래스

### EXPLORE

파일이나 디렉터리를 탐색하는 행동입니다.

- `read_file`
- `grep_search`
- `list_directory`
- `glob_pattern`

### MODIFY

파일을 수정하거나 작성하는 행동입니다.

- `edit_file`
- `write_file`
- `apply_patch`

### EXEC

명령이나 테스트 등을 실행하는 행동입니다.

- `run_bash`
- `run_tests`
- `lint_or_typecheck`

### TALK

사용자와 대화하거나 정보를 요청하는 행동입니다.

- `ask_user`
- `plan_task`
- `web_search`
- `respond_only`

---

## 4. 프로젝트 구조

```text
2026-digital-contest-last-fight/
├── check_env.py
├── train_stage1_lgbm.py
├── train_and_pack.py
├── common_v2.py
├── run_all.py
├── install_env.ps1
├── requirements_local.txt
└── README.md
```

---

## 5. 코드 기능 설명

### `check_env.py`

모델 학습 전에 실행 환경과 데이터 상태를 확인하는 파일입니다.

- Python 및 주요 라이브러리 버전 확인
- PyTorch 및 Transformers 환경 확인
- GPU 사용 가능 여부 확인
- `data/` 폴더의 필수 파일 존재 여부 확인
- 데이터의 기본적인 형식 및 상태 확인

---

### `train_stage1_lgbm.py`

최종 모델 학습 전에 **LightGBM 기반 베이스라인 모델**을 학습하는 파일입니다.

TF-IDF와 정형 특징을 활용하여 1차 모델을 학습하고, 데이터 및 피처 구성 과정이 정상적으로 동작하는지 확인합니다.

---

### `train_and_pack.py`

최종 모델의 학습과 제출용 패키지 생성을 담당하는 핵심 파일입니다.

- `klue/roberta-large` 기반 텍스트 인코더 사용
- 행동 이력 및 세션 정보를 활용한 정형 특징 생성
- 텍스트 특징과 정형 특징을 결합한 하이브리드 모델 구성
- 14개 행동 클래스 및 4개 행동 그룹을 함께 예측
- 검증 데이터를 활용한 클래스별 예측 보정
- 세션 내 행동 순서를 고려한 Viterbi 기반 후처리
- 학습된 모델 및 토크나이저 저장
- 제출용 추론 코드와 모델 파일 자동 패키징

---

### `common_v2.py`

모델 학습에 공통으로 사용되는 기능을 모아둔 파일입니다.

- 텍스트 특징 생성
- 정형 특징 생성
- 정형 특징 인코딩
- 모델 구성
- 세션 단위 후처리

등의 기능을 담당합니다.

---

### `run_all.py`

전체 학습 과정을 순서대로 실행하기 위한 파일입니다.

```text
환경 확인
   ↓
LightGBM 베이스라인 학습
   ↓
최종 모델 학습
   ↓
예측 및 후처리
   ↓
제출 파일 패키징
```

각 단계를 직접 실행하지 않고 전체 과정을 한 번에 실행할 수 있습니다.

---

### `install_env.ps1`

Windows 환경에서 프로젝트 실행에 필요한 환경을 구성하는 PowerShell 스크립트입니다.

Python 3.11 환경을 구성하고 PyTorch 및 프로젝트에 필요한 패키지를 설치한 후 실행 환경을 확인합니다.

---

### `requirements_local.txt`

로컬 개발 환경에서 사용하는 Python 패키지와 버전 정보를 정리한 파일입니다.

---

## 6. 주요 기술 (Tech Stack)

### AI / Machine Learning

- PyTorch
- Transformers
- `klue/roberta-large`
- LightGBM
- scikit-learn

### Data Processing

- NumPy
- SciPy
- TF-IDF
- 정형 특징 (Structured Features)

### Environment

- Python 3.11
- Windows / PowerShell
- CUDA 환경

---

## 7. 실행 방법 (How to Run)

### 1. 데이터 준비

학습 및 테스트에 필요한 데이터는 저장소에 포함되어 있지 않으며 별도로 준비해야 합니다.

```text
data/
├── train.jsonl
├── train_labels.csv
├── test.jsonl
└── sample_submission.csv
```

### 2. 실행 환경 구성

Windows 환경에서 다음 명령어를 실행합니다.

```powershell
.\install_env.ps1
```

### 3. 전체 파이프라인 실행

```powershell
python run_all.py
```

전체 파이프라인은 다음 순서로 실행됩니다.

```text
환경 확인
    ↓
1차 LightGBM 베이스라인
    ↓
2차 최종 모델 학습
    ↓
예측 결과 후처리
    ↓
제출용 파일 생성
```

### 4. 선택 실행

1차 LightGBM 학습을 건너뛰고 최종 모델만 실행:

```powershell
python run_all.py --skip-stage1
```

1차 학습을 빠르게 테스트:

```powershell
python run_all.py --fast-stage1
```

각 단계를 개별적으로 실행할 수도 있습니다.

```powershell
python check_env.py
python train_stage1_lgbm.py
python train_and_pack.py
```

---

## 8. 결과 파일

`train_and_pack.py` 실행이 완료되면 학습된 모델과 제출에 필요한 파일이 생성됩니다.

```text
model_v3/
submit_v3/
submit_v3.zip
```

제출용 패키지는 추론에 필요한 코드와 모델 파일을 포함하여 자동으로 생성됩니다.

---

## 9. 팀원

| 역할 | 이름 |
|---|---|
| 팀장 | 황예지 |
| 팀원 | 나호정 |
| 팀원 | 김윤식 |

---

## 10. 참고사항

본 저장소에는 프로젝트의 주요 코드가 포함되어 있습니다.

학습 데이터와 학습된 모델 가중치는 저장소에 포함되어 있지 않으며, 실제 학습 및 실행을 위해서는 별도의 데이터 준비가 필요합니다.
