# 경한 — SmolVLA 100,000 step (기본 설정에서 학습 길이만 늘림)

공개 seed 평가 결과는 **402 / 500 (80.4%)**입니다. 원본 `eval_smolvla.sh`와 기본 추론 설정으로 쟀습니다.

| T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | T10 | 합계 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 48 | 30 | 23 | 48 | 49 | 50 | 32 | 47 | 43 | 32 | 402 |

평가 결과 원본과 평가 명령은 `../../results/kyunghan_100k/`에 있습니다.

## 가중치

- `pretrained_model/`: `checkpoints/last/pretrained_model`(`last`는 `100000`) 폴더의 파일 7개를 그대로 복사했습니다.
- `model.safetensors`: 906,712,520 bytes
- **md5: `1ccffe520621153cf6fdba3a83e5195b`**
- `train_config.json`: 체크포인트 안의 파일을 그대로 복사했습니다

## 학습 명령

`train_smolvla.sh`가 부르는 `vla_lab/scripts/train_smolvla.py`를 직접 불렀습니다. 실행 위치는 `lightwheel_rby1_transfer`이고 `RBY1_PYTHON=/home/share/anaconda3/envs/lerobot-arena/bin/python`, `R=/home/share/vla_lab_runs`, `HF_HUB_OFFLINE=1`입니다.

```bash
$RBY1_PYTHON vla_lab/scripts/train_smolvla.py --max-vram-gb 15.0 -- --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false --policy.scheduler_decay_steps=100000 --dataset.repo_id=local/RBY1-T1-T10-Oracle --dataset.root=/home/share/datasets/vla_lab/merged/RBY1-T1-T10-Oracle --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}' --batch_size=16 --steps=100000 --save_freq=50000 --log_freq=100 --output_dir=$R/smolvla_t1_t10_frozen_100k
```

원본 `train_smolvla.sh`와 다른 인자는 아래 넷입니다.

| 인자 | 원본 `train_smolvla.sh` | 이 학습 | 비고 |
| --- | --- | --- | --- |
| `--steps` | 25000 | 100000 | 학습 길이 4배 |
| `--policy.scheduler_decay_steps` | 25000 | 100000 | 학습률 감쇠를 학습 길이에 맞춤 |
| `--save_freq` | 5000 | 50000 | 체크포인트 저장 간격. 결과에 영향 없음 |
| `--max-vram-gb` (PyTorch 메모리 상한) | 7.0 | 15.0 | `train_smolvla.sh`에서는 바꿀 수 없어 `.py`를 직접 부름. 실제 사용량은 최대 6.23 GB로 7.0 아래 |
| 그 밖의 인자 | | 원본과 같음 | 시작 모델 `lerobot/smolvla_base`, batch 16, seed 1000, 학습률 1e-4 → 2.5e-6, warmup 1,000 step, VLM 동결, chunk 50, `n_action_steps` 50 |

- 위 명령은 실제 실행한 줄에서 lerobot 기본값과 같은 인자(`--num_workers=4`, `--seed=1000`, `--wandb.enable=false`)와, 앞에 붙인 VRAM 기록(`vla_lab/scripts/vram_monitor.py --out … --`), 로그 저장(`> … .log 2>&1`)을 뺀 것입니다.
- 학습 코드는 고치지 않았습니다.
- 적용된 설정 전체는 `train_config.json`에 있습니다.

학습 중 PyTorch 메모리 사용량은 최대 6.23 GB(프로세스 전체 6,684 MiB)로 원본 상한 7.0 GB보다 작았습니다. 그래서 원본 `train_smolvla.sh`로도 돌릴 수 있고, 그 기준으로 쓰면 아래 한 줄입니다. 상한이 7.0이라는 점만 위 명령과 다릅니다. 이 형태로 직접 돌려 확인하지는 않았습니다.

```bash
./vla_lab/train_smolvla.sh --steps=100000 --policy.scheduler_decay_steps=100000 --save_freq=50000 --output_dir=<출력 폴더>
```

## 학습한 PC

- GPU: NVIDIA RTX 5000 Ada Generation Laptop GPU, 16,376 MiB (드라이버 580.196.07)
- CPU: Intel Core i7-13850HX, RAM 31 GB, Ubuntu 22.04.5
- 학습 시간: 11시간 44분 (2026-12-11 13:00 ~ 12-12 00:44 KST)
- 학습 중 최대 VRAM: 6,684 MiB (`nvidia-smi` 프로세스 기준. PyTorch reserved 6.23 GB, allocated 5.97 GB)

## 확인 부탁에 대한 답

**평가**

- 원본 `./vla_lab/eval_smolvla.sh`로 쟀습니다. `--seeds-dir`, `--horizons`, `--device`는 쓰지 않았고 추론 설정은 기본값입니다(`n_action_steps` 50).
- 10개 task를 한 번에 돌리지 않고 `--tasks`로 셋으로 나눠 같은 GPU에서 동시에 돌렸습니다. 출력 폴더는 하나입니다.
- 세 묶음 중 하나(T5, T3, T2, T8)는 처음 시작할 때 CUDA 메모리 부족으로 죽었습니다. 에피소드를 하나도 돌리기 전이었고, 같은 명령으로 다시 돌렸습니다. 결과에 섞인 에피소드는 없습니다.
- 같은 모델을 같은 명령으로 다시 재면 task당 성공 수가 4~7회까지 달라진 적이 있습니다. 다른 PC에서 다시 재면 402와 똑같이 나오지 않을 수 있습니다.

**시범과 seed**

- 학습 seed는 1000입니다.
- 시범은 500개(task당 50개, seed 0부터 성공한 것만 저장)입니다. **다만 이 PC에서 따로 수집한 것이라 `docs/data_manifest_baseline.json`과 시도 횟수가 5개 task에서 다릅니다.** 실패해서 빠진 seed가 PC마다 달랐기 때문입니다.

| | 이 학습의 시범 | 기준 목록 |
| --- | --- | --- |
| T1 | 51회 시도 (seed 0~50, 26 실패) | 52회 (0~51) |
| T3 | 55회 시도 (seed 0~54, 9·26·38·43·46 실패) | 54회 (0~53) |
| T8 | 51회 시도 (seed 0~50, 23 실패) | 50회 (0~49) |
| T9 | 51회 시도 (seed 0~50, 32 실패) | 52회 (0~51) |
| T10 | 51회 시도 (seed 0~50, 40 실패) | 50회 (0~49) |
| T2, T4, T5, T6, T7 | 50회 시도 (seed 0~49) | 같음 |
| 전체 frame 수 | 188,315 | 188,352 |

- 수집 코드와 oracle은 수업 레포 원본 그대로입니다. 추가 시범이나 다른 조건의 데이터는 섞지 않았습니다.
