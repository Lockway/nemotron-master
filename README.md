# NVIDIA Nemotron Reasoning Challenge Baseline

2026년 1학기 AIKU 활동으로 진행한 프로젝트입니다.

## 팀원
역할 구분은 하였지만, 엄격하게 맡은 일만 하지는 않았고, 맡지 않은 일도 남는 시간에 따라 추가로 진행하였습니다.
| 팀원                            | 역할                                       |
| ------------------------------ | ------------------------------------------ |
| 이찬행     | Leader, Presentation, Pipeline analysis  |
| 김우진     | Problem analysis (Bit manipulation, Cipher) |
| 노윤헌     | Pipeline analysis |
| 엄혜진     | Pipeline analysis |
| 진민재     | Problem analysis (Numeral, Equation) |

## 소개

이 대회의 목표는 NVIDIA Nemotron base model에 LoRA adapter를 학습시켜 Reasoning 문제의 accuracy를 높이는 것입니다. 제출물은 전체 모델이 아니라 LoRA adapter archive이며, baseline은 rank 32 LoRA를 사용합니다.

문제들은 일반적인 수학 benchmark라기보다 few-shot rule induction에 가깝습니다. 각 문제는 여러 개의 input/output 예시를 제공하고, 모델은 그 안에 숨어 있는 변환 규칙을 추론한 뒤 새로운 query에 적용해야 합니다.

주요 문제 유형은 다음과 같습니다.

- `bit_manipulation`: 8-bit 입력의 bit column, NOT, AND/OR/XOR, 등으로 구성된 복합 규칙 추론
- `cipher`: 단어 목록을 활용한 substitution cipher 복호화
- `numeral`: Arabic numeral to Roman numeral 변환
- `unit_conversion`: 예시 input/output에서 변환 계수 추정
- `gravity`: `d = k * t^2` 형태의 parameter 추정
- `equation_numeric_deduce`, `equation_numeric_guess`: 숫자와 기호 연산자의 변환 규칙 추론
- `cryptarithm_deduce`, `cryptarithm_guess`: 위 문제 유형에서 숫자도 기호로 치환된 고난이도 문제

## 방법론

핵심은 모델 학습 자체보다, 학습 데이터를 만드는 규칙 발견 및 reasoning trace 생성 파이프라인에 있습니다.

전체 흐름은 크게 네 단계입니다.

1. **Deterministic reasoning 생성**

   `reasoning.py`가 `problems.jsonl`을 읽고, 카테고리별 `reasoners/` 구현을 실행합니다. 각 reasoner는 모델을 호출하지 않고 휴리스틱 또는 탐색으로 문제를 풀고, 그 계산 과정을 긴 reasoning trace로 작성합니다.

2. **Synthetic augmentation 생성**

   `augmentation.py`가 `augmenters/`의 generator를 실행해 추가 학습 데이터를 만듭니다. 예를 들어 문자 분해, bracket 문자열 합치기/나누기, leading space 제거, bit manipulation 중간 matching task 등이 포함됩니다.

3. **SFT corpus 구성**

   `corpus.py`가 `reasoning/`과 `augmentations/`를 합쳐 tokenized SFT corpus를 만듭니다. prompt token은 loss에서 제외하고, completion/reasoning token만 학습되도록 mask를 구성합니다.

4. **LoRA adapter 학습 및 제출**

   학습은 두 경로가 존재합니다.

   - `train_sft.py`: Tinker 또는 Modal backend를 사용한 training script
   - `kaggle.ipynb`: Kaggle GPU 환경에서 직접 LoRA를 학습하고 `submission.zip`을 생성하는 notebook


## 프로젝트 구조

```text
problems/          # 개별 competition problem JSONL
problems.jsonl     # problem index, category, status, submission
investigators/     # 규칙 발견 및 분석용 실험 스크립트
investigations/    # 발견된 규칙 또는 가설 기록
reasoners/         # 카테고리별 deterministic reasoning generator
reasoning/         # 생성된 reasoning trace
augmenters/        # synthetic augmentation generator
augmentations/     # 생성된 augmentation task
corpus.py          # reasoning + augmentation을 SFT corpus로 변환
train_sft.py       # Tinker/Modal 기반 LoRA 학습 스크립트
kaggle.ipynb       # Kaggle 제출용 학습 notebook
training/sft/      # training logprob, token snapshot, metric 기록
```

## 주요 파일

### `reasoning.py`

카테고리별 reasoner를 실행해 `reasoning/<problem_id>.txt`를 생성합니다. 마지막 `\boxed{...}` 답을 정답과 비교해 `problems.jsonl`의 `status`와 `submission`을 갱신합니다.

### `reasoners/`

문제 유형별 deterministic solver/reasoning generator입니다.

- `bit_manipulation.py`: bit column 후보와 stride-consistent rule vector를 이용한 8-bit 규칙 추론
- `cipher.py`: substitution mapping과 Wonderland word matching 기반 복호화
- `equation_numeric.py`: concatenation, arithmetic, digit-wise operation, reversed operand/result 후보 탐색
- `cryptarithm.py`: forward/reverse concatenation 중심 symbolic reasoning
- `gravity.py`, `unit_conversion.py`: parameter 또는 conversion factor 추정
- `numeral.py`: Roman numeral 변환

### `augmentation.py`, `augmenters/`

모델이 배워야 할 low-level text transformation 능력을 위한 synthetic task를 생성합니다.

### `corpus.py`

SFT 학습용 token/mask corpus를 생성합니다.

출력은 다음과 같습니다.

```text
corpus.jsonl
corpus/<problem_id>/synthetic.jsonl
```

새로운 corpus를 학습하려면 이 경로를 새 Kaggle Dataset 또는 새 run 경로로 바꿔야 합니다.

## 환경 설정

### 로컬 환경

로컬에서는 conda 환경을 사용하는 것을 권장합니다. 로컬의 주된 역할은 대형 모델 학습이 아니라 다음 작업입니다.

- deterministic reasoner 실행
- augmentation 생성
- corpus 생성 및 검증
- rule unknown/hypothesis formed 문제 분석
- Kaggle notebook 입력 포맷 생성

### Kaggle 환경

대형 모델 학습과 제출물 생성은 Kaggle notebook에서 수행합니다.

- `kaggle.ipynb` 실행
- NVIDIA Blackwell Pro RTX 6000 GPU 사용
- base Nemotron model 로드
- LoRA adapter 학습
- `submission.zip` 생성

## 사용 방법

### 정적 페이지 확인

이 repository에는 생성된 synthetic data, corpus, training log, metric을 확인할 수 있는 정적 페이지가 포함되어 있습니다.

```sh
./serve.sh
```

실행 후 다음 주소에서 확인할 수 있습니다.

```text
http://localhost:33304/
```

주요 페이지:

- `synthetic.html`: 문제별 prompt, answer, reasoning, investigation 확인
- `corpus.html`: token/mask 단위 corpus 확인
- `training.html`: problem별 logprob 변화 확인
- `metrics.html`: run별 loss, min logprob, gradient norm, learning rate 확인

### 로컬 데이터 생성 파이프라인

로컬에서 빠르게 실행할 수 있는 데이터 생성 파이프라인은 다음 순서입니다.

```sh
python3 reasoning.py
python3 augmentation.py
python3 corpus.py
```

### Kaggle 학습 및 제출

Kaggle에서 `kaggle.ipynb`를 실행하면 notebook이 adapter files를 저장하고 `submission.zip`을 생성합니다.

현재 notebook은 기존 run `04-08-16-14`의 token snapshot을 읽도록 되어 있으므로, 새 데이터를 학습하려면 다음을 먼저 해야 합니다.

1. 로컬에서 reasoning/augmentation/corpus 재생성
2. 해당 산출물을 Kaggle Dataset으로 업로드
3. `kaggle.ipynb`의 `CORPUS_PATH`, `TRAIN_ORDER_PATH` 수정
4. notebook 실행 후 `submission.zip` 제출
