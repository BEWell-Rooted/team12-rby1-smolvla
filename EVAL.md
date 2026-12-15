# 평가 명령 — 12조 최종 모델

- 최종 모델: **W 파지 프레임 가중 학습** — `lerobot/smolvla_base`에서 시작해 10만 step 학습. 그리퍼가 닫히기 전 50 step부터 닫힌 뒤 10 step까지의 프레임(전체의 21.8%)에서 손실을 3배로 했다. 학습 seed 1000, 마지막 체크포인트(100000).
- 가중치 폴더: `models/W_graspweight3_100k/pretrained_model/`
- `model.safetensors` md5: `80001f7fc23b54dbf210efe50bd3696a` (906,712,520 bytes)
- 모델 구조와 저장 파일은 원본 SmolVLA와 같다. 학습 때 손실만 바꿨다.
- 평가 코드: 수업 레포 `lightwheel_rby1_transfer`의 원본 `eval_smolvla.sh` 그대로. 추가 패키지와 코드 변경이 필요 없다.
- 추론 설정: 기본값 (바꾼 인자 없음, chunk 50, `n_action_steps` 50)

## 1) 최종 모델 내려받기 (`pretrained_model` 폴더 하나, Git LFS)

```bash
git lfs install
git clone https://github.com/BEWell-Rooted/team12-rby1-smolvla.git
md5sum team12-rby1-smolvla/models/W_graspweight3_100k/pretrained_model/model.safetensors   # 80001f7fc23b54dbf210efe50bd3696a 와 같아야 함
```

## 2) 평가 (공개 seed 100000~100049, task당 50회)

```bash
cd ~/lightwheel_rby1_transfer
./vla_lab/eval_smolvla.sh \
    --policy-path <clone 위치>/team12-rby1-smolvla/models/W_graspweight3_100k/pretrained_model \
    --output ~/vla_lab_runs/eval_team12
```

## 우리 결과

- 합계: **387 / 500 (77.4%)**. 같은 seed에서 Baseline(2.5만 step, 3회 평균)은 281.3 ± 5.0이었다.

  | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | T10 | 합계 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | 48 | 42 | 27 | 40 | 46 | 50 | 23 | 47 | 31 | 33 | 387 |

- 잰 곳과 방법:
  - T1~T8과 T10은 위 명령을 `--tasks`로 나눠 dell05(RTX 3090)와 DGX Spark 1~3호기에서 돌렸다. 조건마다 50회를 먼저 끝낸 기기의 값을 쓴다.
  - T9는 한 회에 9~25분이 걸린다. 그래서 순차 평가(dell05·spark3)에 더해, 남은 공개 seed를 `--seeds-dir`로 나눠 spark1·spark2에서 돌린 값을 seed마다 하나씩 합쳤다. 이 부분은 원본 명령 그대로가 아니다.
- seed별 결과와 출처: [`results/W_graspweight3_100k/`](results/W_graspweight3_100k/)
- 평가 VRAM: 프로세스당 약 4.9 GB (dell05 `nvidia-smi`). 학습 최대 reserved는 6.10 GB(상한 7.5 GB). 모두 16 GB 이하다.
- 같은 모델을 같은 명령으로 다시 재면 task당 성공 수가 몇 회 달라질 수 있다. Baseline 3회 평가의 표준편차는 5.0이었다.
