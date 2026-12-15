# 준성 — SmolVLA trainable FP32 / 25,000 steps

이 폴더는 UPLOAD_GUIDE.md의 `junsung_fp32` 항목에 해당하는 로컬 실험 자료입니다.
평가 결과는 **321/500 (64.2%)**이며, **저장된 dtype을 복원하는 변경 로더로 측정했습니다. 원본 로더를 사용한 공식 평가 점수는 이 자료에서 확인되지 않았습니다.**

## 모델과 무결성

- 원본 체크포인트: `/home/muzin/vla_lab_runs/precision_fp32_b16_20261213/trainable_fp32/checkpoints/025000/pretrained_model`
- `checkpoints/last`가 가리키는 step: `025000`
- `pretrained_model/`의 8개 파일을 모두 원본 그대로 복사했습니다. 정규화 텐서와 processor 설정도 포함합니다.
- `model.safetensors`: **1,099,927,592 bytes** (약 1.10 GB / 1.024 GiB)
- **MD5: `7c149eb70d247f4b7fac28656b7c821d`**
- `train_config.json`은 체크포인트 내부 파일을 변경 없이 복사했습니다.
- 검증: 이 폴더에서 `md5sum -c model.md5`를 실행합니다.
- 학습되는 99,880,992개 파라미터와 Adam 상태는 FP32입니다. 동결 VLM 350,165,184개 파라미터는 BF16을 유지하며, 학습 TF32 matmul은 켜져 있습니다. 전체 모델을 IEEE FP32로 바꾼 실험은 아닙니다.

## 실제 학습 명령과 설정

실행 위치: `/home/muzin/lightwheel_rby1_transfer`; conda 환경: `lerobot-arena`; `HF_HUB_OFFLINE=1`.
아래는 셸 기록에서 변수값을 풀어 쓴 실제 학습 호출입니다. VRAM 모니터 및 tee를 포함한 기록 원문은 `train_command.txt`에 있습니다.

```bash
./run_python.sh /home/muzin/IsaacLab_RS/smolvla_precision_support.py train --from-base --precision trainable_fp32 --match-baseline /home/muzin/vla_lab_runs/smolvla_t1_t10/checkpoints/025000/pretrained_model --dataset-root /home/muzin/datasets/vla_lab/merged/RBY1-T1-T10-Oracle --output-dir /home/muzin/vla_lab_runs/precision_fp32_b16_20261213/trainable_fp32 --steps 25000 --batch-size 16 --seed 1000 --lr 1e-4 --final-lr 2.5e-6 --warmup-steps 1000 --save-freq 5000 --max-vram-gb 7
```

`train_smolvla.sh` 대신 첨부 helper를 실행했고, helper가 원본 `vla_lab/scripts/train_smolvla.py`를 호출했습니다.
내부 학습 인자 전체는 `effective_training_args.txt`와 `trainable_fp32.precision.json`에 보존했습니다.

| 항목 | 값 |
| --- | --- |
| 시작 모델 | lerobot/smolvla_base, revision `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` |
| 학습 방식 | base에서 새로 학습, resume=false, 새 optimizer |
| steps / batch / seed | 25,000 / 16 / 1000 |
| LR / 최종 LR | 1e-4 / 2.5e-6 |
| warmup / decay steps | 1,000 / 25,000 |
| save / log frequency | 5,000 / 100 |
| workers / AMP | 4 / 끔 (`use_amp=false`, `ACCELERATE_MIXED_PRECISION=no`) |
| observation / chunk / action steps | 1 / 50 / 50 |
| 학습부 | action expert 및 state projection; VLM 동결 |
| PyTorch VRAM cap | 7.0 GB |
| 데이터 | 원본 500개 멀티태스크 데이터셋, 15 fps, 188,389 frames |

원본 셸의 25,000 steps, batch 16, seed 1000, 데이터 경로 및 카메라 rename map을 유지했습니다.
추가로 FP32 변환, base revision 고정, baseline 설정 일치 검사, AMP 해제 및 optimizer/LR/정책 설정의 명시를 적용했습니다.
recovery/live-retry/history 데이터셋이나 추가 시범은 이 학습에 사용하지 않았습니다.

## 학습 PC와 소요 시간

- 로컬 PC: NVIDIA GeForce RTX 3080 12 GiB, Intel Core i7-13700K, RAM 약 64 GB.
- 학습 기록: 2026-12-13 15:26:05 ~ 18:30:14 KST (VRAM 모니터 기준).
- 학습 함수 소요 시간: 11046.132초, 약 3시간 4분 6초.
- 학습 모니터 최대 VRAM: 7,370 MiB; PyTorch 로그 reserved 6.92 GB / allocated 6.55 GB.
- 평가 당시 GPU/드라이버는 로그에서 확인했습니다. 학습 로그는 GPU 모델명 없이 총 메모리 11.6 GB를 기록합니다.
- 평가 PC/날짜의 상세 근거: `../../results/junsung_fp32/machine.txt`, `machine_log_excerpt.txt`.

## 코드 변경분

`changes.patch`는 당시 사용한 `smolvla_precision_support.py`를 새 파일로 추가하는 패치입니다.
원본 course trainer/evaluator 파일 자체는 수정하지 않고 실행 시 hook을 설치했으므로, 원본 파일의 직접 수정 diff는 없습니다.
패치와 동봉 Python 파일은 서로 동일하며, helper SHA256은 학습 감사 기록과 일치합니다.

`168a973209691b334f71bd26a32a02e6529da232c5b31bf2886409daf0b27dac`

1. `promote_trainable`: optimizer 생성 전에 학습 대상 파라미터만 FP32로 바꿉니다.
2. `train`: 원본 trainer를 감싸 AMP 비활성화, 새 optimizer, 정규화 통계, dtype 및 학습 설정을 검증·기록합니다.
3. `restore_saved_dtypes` / `install_loader`: 가중치를 복사하기 전에 safetensors의 저장 dtype으로 대상 텐서를 바꿉니다. FP32 학습부가 BF16 모듈에 로드되며 반올림되는 것을 방지합니다.
4. `PolicyImportHook` / `eval_task`: Isaac Sim 초기화 이후 위 로더를 설치한 뒤 원본 evaluator를 실행합니다.

패치는 `smolvla_precision_support.py`가 없는 디렉터리에서 `git apply --check changes.patch` 및 실제 적용으로 검증했습니다.
다른 PC에서 사용할 때 helper 상단의 `PROJECT`, `BASE`, `DATA` 경로와 실행 명령 경로를 해당 PC에 맞춰야 합니다.
원본 재현을 위해 첨부한 코드의 절대 경로를 임의로 변경하지 않았습니다. 공식 평가는 이 helper를 거치지 않습니다.

## 평가 조건과 결과

- **변경 로더 사용. `./vla_lab/eval_smolvla.sh` 직접 실행 결과가 아닙니다.**
- 실제 평가 명령: `../../results/junsung_fp32/eval_command.txt`.
- T1~T10 각각 50회. 모든 평가 seed가 원본 `eval_seeds`의 100000~100049와 일치합니다.
- `--seeds-dir`, `--horizons`, `--device`는 지정하지 않았습니다. 기본 CUDA와 task별 기본 horizon을 사용했습니다.
- helper가 `--n-action-steps 50`을 명시했으며, 체크포인트 기본값 50과 같습니다. chunk=50, n_obs_steps=1, num_steps=10입니다.
- 평가 기간: 2026-12-14 22:37:09 ~ 2026-12-15 10:25:37 KST.
- 500개 개별 결과, task summary 및 결과 합계를 대조했습니다. 근거는 results 폴더의 `verification.json`, task별 `episodes.json` / `summary.json`입니다.

| Task | 성공/전체 | 성공률 |
| --- | --- | --- |
| T1 | 45/50 | 90% |
| T2 | 33/50 | 66% |
| T3 | 6/50 | 12% |
| T4 | 39/50 | 78% |
| T5 | 48/50 | 96% |
| T6 | 50/50 | 100% |
| T7 | 8/50 | 16% |
| T8 | 39/50 | 78% |
| T9 | 31/50 | 62% |
| T10 | 22/50 | 44% |
| 전체 | 321/500 | 64.2% |

## 시범 데이터 확인과 차이

병합 데이터의 episode 메타데이터에서 **10개 task 각각 50개, 총 500개**를 확인했습니다.
현재 info/stats SHA256도 학습 당시 기록과 일치하며, 학습 seed는 **1000**입니다.

**수집 seed가 기준과 완전히 같은지는 확인되지 않았습니다.** 셸 기록에는 seed 0부터 수집한 명령이 있으나,
현재 T3 수집 요약은 시도 seed 9~69, 첫 저장 seed 13이며 삭제/복구 기록도 존재합니다.
T1/T2와 일부 task에도 실패 후 추가 seed로 채운 기록이 있습니다. 병합 episode 메타데이터에는 수집 seed가 없어
현재 수집 로그와 모든 병합 episode의 대응을 확정할 수 없습니다. 따라서 “기준 seed 0 시범과 완전히 동일”이라고 표기하지 않습니다.
원본 요약과 세부 근거는 `data_evidence/`, `dataset_provenance.json`에 있습니다.

## 업로드 범위

팀 저장소의 `models/junsung_fp32/`, `results/junsung_fp32/`에 이 두 폴더를 복사하면 됩니다.
`*.safetensors`는 팀 저장소의 Git LFS 설정을 확인한 뒤 업로드합니다.
영상, npz, optimizer/training_state 및 checkpoints 폴더는 포함하지 않았습니다.
원본 결과 JSON의 영상 파일명 참조는 보존했으며, 해당 영상 파일은 포함하지 않았습니다.
