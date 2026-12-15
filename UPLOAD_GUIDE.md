# 업로드 안내 — 경한 10만 step 모델

경한 10만 step 모델(공개 seed 402/500)이 최종 제출 모델 후보입니다. 아래 4가지를 **12/15(화) 21:00까지** 올려 주세요. 제출 마감은 23:59이고, 남은 시간에 받아서 평가 명령을 한 번 돌려 볼 예정입니다.

## 1. 가중치 (레포 밖)

GitHub는 100MB가 넘는 파일을 받지 않습니다. 그래서 `checkpoints/last/pretrained_model` 폴더(약 865MB)는 아래 중 한 곳에 올려 주세요.

- **Hugging Face 모델 레포 (권장)**: 본인 계정에 레포를 만들어 폴더 내용을 그대로 올립니다. 채점자가 받을 수 있게 public으로 둡니다.
  ```bash
  huggingface-cli upload <HF아이디>/team12-smolvla-100k <...>/checkpoints/last/pretrained_model .
  ```
- **Google Drive**: 폴더를 zip으로 묶어 올리고 "링크가 있는 모든 사용자" 보기 권한으로 둡니다.

## 2. md5와 학습 명령 → `models/README.md`의 "10만 step (경한)" 줄

```bash
md5sum <...>/checkpoints/last/pretrained_model/model.safetensors
```

- 가중치 주소, md5, 실제로 친 학습 명령 한 줄(원본 `train_smolvla.sh`에서 바꾼 인자 전부)을 표에 적습니다.
- 체크포인트 안의 `train_config.json`도 `models/kyunghan_100k/train_config.json`으로 복사해서 같이 올려 주세요(작은 파일입니다).

## 3. 평가 결과 → `results/kyunghan_100k/`

402/500을 낸 평가 폴더에서 다음을 올립니다.

- `results.json`
- `failure_analysis.json` (있으면)
- `eval_command.txt`: 실제로 친 평가 명령 그대로
- `machine.txt`: GPU, 드라이버, 평가 날짜

영상(mp4)과 npz는 올리지 않습니다. `.gitignore`가 막습니다.

## 4. 올리는 방법

```bash
git clone https://github.com/BEWell-Rooted/team12-rby1-smolvla.git
cd team12-rby1-smolvla
# 파일 추가·수정
git add models/README.md models/kyunghan_100k results/kyunghan_100k
git commit -m "kyunghan 100k: weights link, md5, train config, eval results"
git push
```

## 확인 부탁

- 평가는 원본 `./vla_lab/eval_smolvla.sh`로 했나요? `--seeds-dir`, `--horizons`, `--device`를 쓰지 않았고, 추론 설정은 기본값이었나요?
- 시범은 기준과 같은 500개(task당 50, seed 0부터)이고, 학습 seed는 1000이었나요?
- 다르면 `models/README.md`의 그 줄에 적어 주세요.
