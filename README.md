# RB-Y1 SmolVLA 성공률 향상 — 12조 팀 프로젝트 제출 레포

12조: 김경한 · 박형근 · 오준성

> 최종 모델: **W 파지 프레임 가중 학습** (387 / 500). 평가 명령은 [`EVAL.md`](EVAL.md).

RB-Y1 양팔 로봇의 10개 조작 과제(T1~T10)에서 SmolVLA 정책의 성공률을 높이는 과제다. 기준 모델의 실패를 궤적 기록으로 진단했다. 가설마다 조건, 예측, 판정 규칙을 결과를 보기 전에 고정했다([`docs/prereg.md`](docs/prereg.md)). 그다음 한 번에 한 요인씩 바꿔 판정했다.

## 팀원과 역할

| 이름 | 역할 |
| --- | --- |
| 김경한 | 학습량 확장(2.5만 → 10만 step), 재계획과 팔 자세 입력 진단, 팔 자세 잡음 실험 |
| 박형근 | 팀 리드, 실패 단계 진단, 시범 개입 실험 4개, 학습 개입(W·P), 평가 환경(DGX Spark·dell05) |
| 오준성 | 학습 정밀도(FP32) 실험, 전체 평가와 실패 원인 집계 |

## 최종 모델

| 항목 | 값 |
| --- | --- |
| 조건 | W 파지 프레임 가중 학습: 그리퍼가 닫히기 전 50 step ~ 닫힌 뒤 10 step 프레임의 손실 ×3, 10만 step |
| 가중치 | `models/W_graspweight3_100k/pretrained_model/` (Git LFS, [`models/README.md`](models/README.md)) |
| `model.safetensors` md5 | `80001f7fc23b54dbf210efe50bd3696a` |
| 공개 seed 결과 | 387 / 500 (Baseline 281.3 ± 5.0) |
| 평가 명령 | [`EVAL.md`](EVAL.md) (수업 레포의 원본 `./vla_lab/eval_smolvla.sh`, 추론 설정 기본값) |

선택: 같은 공개 seed 500회에서 경한 10만 step 402, W 387, P 379였다. 합계는 경한 10만 step이 가장 높았지만, 최종 모델은 **W**로 냈다(12/15 20:20 형근 결정). 이유는 셋이다.

- 채점 기준은 진단, 가설, 설계, 분석, 독창성이다. W는 진단(Baseline 실패 219회 중 파지 103회)에서 바로 나온 방법이다.
- 처음 정한 규칙(W·P 중 합계가 높은 쪽)으로도 W가 최종이다(387 > 379).
- 경한 10만 step은 W·P와 같은 10만 step 기본 설정이다. 그래서 학습 길이 효과를 보여 주는 대조군으로 쓴다.

이 결정은 결과를 본 뒤에 했다. 과정은 팀 레포의 작업 기록(`docs/log_1214.md`)에 그대로 남겼다.

## 결과

공개 seed 100000~100049, task당 50회, 원본 평가 명령으로 쟀다. 기준과 2.5만 step 시범 조건은 같은 모델을 3회 평가한 평균 ± 표준편차(n−1)다.

| 조건 | 바꾼 것 하나 | 학습 step | 합계 / 500 | 잰 곳 |
| --- | --- | --- | --- | --- |
| 기준 | — | 25,000 | 281.3 ± 5.0 | DGX Spark, 3회 |
| A 서랍 시범의 여유 | T4 시범의 당김 0.14 → 0.18m | 25,000 | 302.3 ± 3.8 | DGX Spark, 3회 |
| R′ 고정 보정 시범 | T3·T10 시범을 참값 xy 보정 궤적으로 | 25,000 | 271.0 ± 3.0 | DGX Spark, 3회 |
| N 확인 구간 | 집기 7개 task 시범에 닫은 뒤 3cm 들고 0.6초 멈춤 | 25,000 | 280.3 ± 8.0 | DGX Spark, 3회 |
| G 확인 + 다시 잡기 | N에 더해 시범 40%에서 일부러 비켜 닫고 다시 잡기 | 25,000 | 193.0 ± 6.9 | DGX Spark, 3회 |
| FP32 (준성) | 학습 파라미터·AdamW 상태 BF16 → FP32 (VLM은 BF16) | 25,000 | 321 | 준성 PC, 1회 (변경 로더로 측정) |
| 10만 step (경한) | 학습 step 2.5만 → 10만 | 100,000 | 402 | 경한 PC, 1회 (경한 PC에서 따로 학습한 Baseline 303) |
| **W 파지 프레임 가중 학습 (최종)** | 닫힘 전 50 step ~ 닫힘 뒤 10 step 프레임의 손실 ×3 | 100,000 | **387** | dell05·DGX Spark, 1회 (T9는 seed 나눠 측정) |
| P 파지 자세 예측 보조 학습 | 다음 파지 시점의 팔 관절 변화를 예측하는 보조 손실 ×0.1 | 100,000 | 379 | dell05·DGX Spark, 1회 (T9는 seed 나눠 측정) |

task별 성공 수 (50회 중):

| task | 기준 (3회 평균) | FP32 (준성) | 10만 step (경한) | W (최종) | P |
| --- | --- | --- | --- | --- | --- |
| T1 | 42.0 | 45 | 48 | 48 | 48 |
| T2 | 27.3 | 33 | 30 | 42 | 30 |
| T3 | 10.7 | 6 | 23 | 27 | 16 |
| T4 | 18.7 | 39 | 48 | 40 | 43 |
| T5 | 43.7 | 48 | 49 | 46 | 49 |
| T6 | 49.3 | 50 | 50 | 50 | 50 |
| T7 | 14.0 | 8 | 32 | 23 | 27 |
| T8 | 38.7 | 39 | 47 | 47 | 50 |
| T9 | 26.7 | 31 | 43 | 31 | 37 |
| T10 | 10.3 | 22 | 32 | 33 | 29 |
| 합계 | 281.3 | 321 | 402 | 387 | 379 |

실패 단계(기준, 실패 218.7회의 3회 평균): 접근 3.7, 파지 103.0, 운반 29.0, 배치·조작 76.3, 시간 초과 6.7.

### 비교의 한계

- **PC마다 Baseline이 다르다.** 같은 가중치를 여러 PC에서 잰 값이 아니다.

  | PC | Baseline (2.5만 step) | 비고 |
  | --- | --- | --- |
  | 형근 (DGX Spark 평가) | 281.3 ± 5.0 (3회) | 이 레포의 Baseline |
  | 경한 (RTX 5000 Ada Laptop) | 303 (1회) | 경한 PC에서 데모를 따로 모아 따로 학습 |
  | 준성 (RTX 3080) | 기록 없음 | |

  303과 281의 차이에는 데모·학습 차이와 평가 기기 차이가 섞여 있다. 그래서 PC가 다른 경한 10만 step(402)과 W(387)의 차이는 그대로 비교하기 어렵다. 같은 PC 안의 비교(경한 303 → 402, 우리 281.3 → W 387 · P 379)가 더 믿을 만하다.
- **10만 step 조건은 평가가 1회다.** 표준편차는 Baseline 3회의 5.0을 참고 폭으로 쓴다.
- **W·P의 T9는 seed를 나눠 쟀다.** 원본 명령으로 순차 평가한 값에, 남은 공개 seed를 `--seeds-dir`로 나눠 돈 값을 seed마다 하나씩 합쳤다.
- **FP32(준성) 321은 저장 dtype을 복원하는 변경 로더로 쟀다.** 원본 로더로 잰 값은 없다.

평가 결과 원본(`results.json`, `failure_analysis.json`)은 [`results/`](results/README.md)에 조건별로 둔다.

## 자원과 규칙

| 항목 | 값 |
| --- | --- |
| 시작 모델 | `lerobot/smolvla_base` |
| 시범 | 모든 조건 500개 (task당 50개), 수집 seed 0~9999 안 ([`docs/data_manifest_*.json`](docs/)) |
| 학습 | batch 16, 학습 seed 1000, 마지막 체크포인트 |
| VRAM | 학습·평가 모두 16GB 이하 (프로세스별 nvidia-smi 최대 6.7GB 안팎). 최종 모델(W) 평가는 프로세스당 약 4.9GB, 학습 최대 reserved 6.10GB |
| 평가 | 원본 `./vla_lab/eval_smolvla.sh`, 추론 설정 기본값, `--horizons`·`--device` 안 씀. `--seeds-dir`는 W·P의 T9를 공개 seed 범위로 나눠 돌릴 때만 씀 |

## 재현 순서

수업 레포 `lightwheel_rby1_transfer`(commit `6e869d5`)에 [`lw_changes/`](lw_changes/README.md) 패치를 적용한다. 평가, 환경, 오라클, 학습 스크립트는 고치지 않았고 새 파일만 더했다.

```bash
# 1) 데이터: 기준 시범 500개 (task당 50, seed 0부터). 수업 매뉴얼과 같음
./vla_lab/collect_oracle.sh --task <T> --num-demos 50 --seed-start 0 --output <시범 폴더>
./export_dataset.sh --output <시범 폴더> --format rby1 --validate

# 2-a) 기준·경한 10만 step: 원본 학습 스크립트 (10만 step은 step 수만 바꿈, 자세한 명령은 models/README.md)
VLA_DATASET_ROOT=<병합 폴더> ./vla_lab/train_smolvla.sh --output_dir <폴더>

# 2-b) W·P: 손실만 바꾼 10만 step 변형 학습 (저장되는 모델 구조는 원본과 같음)
OUT=<폴더> DATASET_ROOT=<병합 폴더> training/train_variant.sh --grasp-weight 3        # W
OUT=<폴더> DATASET_ROOT=<병합 폴더> training/train_variant.sh --foresight-coef 0.1    # P

# 3) 평가 (공식): EVAL.md
```

## 폴더 안내

| 폴더 | 내용 |
| --- | --- |
| [`EVAL.md`](EVAL.md) | 최종 모델 내려받기와 평가 명령 |
| [`models/`](models/README.md) | 가중치(Git LFS), md5, 학습 명령 |
| [`results/`](results/README.md) | 조건별 평가 결과 원본 |
| [`training/`](training/) | W·P 변형 학습 스크립트 |
| [`lw_changes/`](lw_changes/README.md) | 수업 레포 변경분 (패치와 파일 사본) |
| [`docs/`](docs/) | 사전 등록(`prereg.md`), 조건별 시범 기록 |
| [`UPLOAD_GUIDE.md`](UPLOAD_GUIDE.md) | 팀원이 모델·결과를 올리는 방법 |

## 환경

| 레포 | commit |
| --- | --- |
| lightwheel_rby1_transfer | `6e869d5` + [`lw_changes/`](lw_changes/README.md) |
| rby1-sim-isaac | `146bec3` |
| IsaacLab_RS | `e83a5d2` |
| lerobot | `0b067df` (v0.4.3) |

Isaac Sim 5.1.0, Python 3.11에서 돌렸다. 수집과 평가, 2.5만 step 학습은 DGX Spark(GB10, aarch64)에서 했다. W·P 10만 step 학습은 RTX 6000 Ada에서, W·P 평가는 dell05(RTX 3090)에서 했다.
