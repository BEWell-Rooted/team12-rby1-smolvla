# 업로드 안내 — 경한 · 준성

각자 **자기 브랜치**에 올리고 PR을 열어 주세요. `main`에는 직접 push하지 않습니다. 형근이 확인하고 `main`에 합칩니다. 시한은 **12/15(화) 21:00**입니다. 제출 마감은 23:59이고, 남은 시간에 받아서 평가 명령을 한 번 돌려 볼 예정입니다.

| 사람 | 브랜치 | 올릴 폴더 | 무엇 |
| --- | --- | --- | --- |
| 경한 | `kyunghan` | `models/kyunghan_100k/`, `results/kyunghan_100k/` | 10만 step 모델(402/500): 최종 제출 후보라 **가중치 주소와 md5가 꼭 필요** |
| 준성 | `junsung` | `models/junsung_fp32/`, `results/junsung_fp32/` | FP32 2.5만 step(321/500): 바꾼 코드와 평가 결과. 가중치는 있으면 |

두 사람이 서로 다른 폴더에만 파일을 만들면 충돌이 나지 않습니다. 루트 `README.md`와 `models/README.md` 표는 형근이 합친 뒤 고칩니다.

## 1. 브랜치 만들기와 올리기

```bash
git clone https://github.com/BEWell-Rooted/team12-rby1-smolvla.git
cd team12-rby1-smolvla
git checkout -b kyunghan          # 준성: git checkout -b junsung
# 아래 2~4의 파일을 자기 폴더에 넣는다
git add models/kyunghan_100k results/kyunghan_100k      # 준성: models/junsung_fp32 results/junsung_fp32
git commit -m "kyunghan 100k: weights link, md5, train config, eval results"
git push -u origin kyunghan
gh pr create --base main --fill   # 또는 GitHub 웹에서 "Compare & pull request"
```

## 2. 가중치 (레포 밖) → `models/<이름>/README.md`에 주소

GitHub는 100MB가 넘는 파일을 받지 않습니다. 그래서 `checkpoints/last/pretrained_model` 폴더(약 865MB)는 아래 중 한 곳에 올립니다.

- **Hugging Face 모델 레포 (권장)**: 본인 계정에 레포를 만들어 폴더 내용을 그대로 올립니다. 채점자가 받을 수 있게 public으로 둡니다.
  ```bash
  huggingface-cli upload <HF아이디>/team12-smolvla-100k <...>/checkpoints/last/pretrained_model .
  ```
- **Google Drive**: 폴더를 zip으로 묶어 올리고 "링크가 있는 모든 사용자" 보기 권한으로 둡니다.

## 3. `models/<이름>/` 에 넣을 것

- `README.md`: 아래 항목을 적습니다.
  - 가중치 주소
  - `model.safetensors`의 md5 (`md5sum <...>/pretrained_model/model.safetensors`)
  - 실제로 친 학습 명령 한 줄 (원본 `train_smolvla.sh`에서 바꾼 인자 전부)
  - 학습한 PC (GPU, 학습 시간)
- `train_config.json`: 체크포인트 안의 파일을 그대로 복사합니다(작은 파일).
- **준성만** `changes.patch`와 설명: FP32로 바꾼 학습 코드와 평가 로더 변경분입니다.
  - 공식 평가는 원본 `eval_smolvla.sh`(원본 로더)로만 잽니다. 그래서 321을 원본 로더로 쟀는지, 바꾼 로더로 쟀는지 꼭 적어 주세요.

## 4. `results/<이름>/` 에 넣을 것

평가 폴더에서 다음을 올립니다.

- `results.json`
- `failure_analysis.json` (있으면)
- `eval_command.txt`: 실제로 친 평가 명령 그대로
- `machine.txt`: GPU, 드라이버, 평가 날짜

영상(mp4), npz, 가중치 파일은 올리지 않습니다. `.gitignore`가 막습니다.

## 확인 부탁

- 평가는 원본 `./vla_lab/eval_smolvla.sh`로 했나요? `--seeds-dir`, `--horizons`, `--device`를 쓰지 않았고, 추론 설정은 기본값이었나요?
- 시범은 기준과 같은 500개(task당 50, seed 0부터)이고, 학습 seed는 1000이었나요?
- 다르면 `models/<이름>/README.md`에 적어 주세요.
