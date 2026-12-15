# 업로드 안내 — 경한 · 준성

각자 **자기 브랜치**에 올리고 PR을 열어 주세요. `main`에는 직접 push하지 않습니다. 형근이 확인하고 `main`에 합칩니다. 시한은 **12/15(화) 21:00**입니다. 제출 마감은 23:59이고, 남은 시간에 받아서 평가 명령을 한 번 돌려 볼 예정입니다.

| 사람 | 브랜치 | 올릴 폴더 | 무엇 |
| --- | --- | --- | --- |
| 경한 | `kyunghan` | `models/kyunghan_100k/`, `results/kyunghan_100k/` | 10만 step 모델(402/500): 최종 제출 후보라 **가중치(`pretrained_model` 폴더 통째로)가 꼭 필요** |
| 준성 | `junsung` | `models/junsung_fp32/`, `results/junsung_fp32/` | FP32 2.5만 step(321/500): 바꾼 코드, 평가 결과, 가중치 |

두 사람이 서로 다른 폴더에만 파일을 만들면 충돌이 나지 않습니다. 루트 `README.md`와 `models/README.md` 표는 형근이 합친 뒤 고칩니다.

## 1. 브랜치 만들기와 올리기

```bash
git lfs install                   # git-lfs 가 없으면 먼저 설치 (sudo apt install git-lfs)
git clone https://github.com/BEWell-Rooted/team12-rby1-smolvla.git
cd team12-rby1-smolvla
git checkout -b kyunghan          # 준성: git checkout -b junsung
# 아래 2~4의 파일을 자기 폴더에 넣는다
git add models/kyunghan_100k results/kyunghan_100k      # 준성: models/junsung_fp32 results/junsung_fp32
git lfs status                    # model.safetensors 가 "LFS" 로 잡혔는지 확인
git commit -m "kyunghan 100k: weights (LFS), md5, train config, eval results"
git push -u origin kyunghan
gh pr create --base main --fill   # 또는 GitHub 웹에서 "Compare & pull request"
```

## 2. 가중치 → `models/<이름>/pretrained_model/` (Git LFS)

`checkpoints/last/pretrained_model` 폴더(약 865MB)를 **통째로** `models/<이름>/pretrained_model/`에 복사합니다. 레포에 `.gitattributes`가 이미 있어서 `models/` 아래의 `*.safetensors`는 자동으로 Git LFS로 올라갑니다. 따로 `git lfs track`을 할 필요는 없습니다.

```bash
cp -r <...>/checkpoints/last/pretrained_model models/kyunghan_100k/
md5sum models/kyunghan_100k/pretrained_model/model.safetensors
```

- push가 900MB라 몇 분 걸립니다.
- `git lfs status`에서 `model.safetensors`가 LFS로 안 잡히면 push하지 말고 알려 주세요. 그대로 올리면 GitHub가 100MB 넘는 파일이라 거절합니다.

## 3. `models/<이름>/` 에 넣을 것

- `pretrained_model/`: 위 2번의 가중치 폴더
- `README.md`: 아래 항목을 적습니다.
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

영상(mp4), npz, `checkpoints/` 폴더는 올리지 않습니다. `.gitignore`가 막습니다. 가중치는 `models/<이름>/pretrained_model/`에만 둡니다.

## 확인 부탁

- 평가는 원본 `./vla_lab/eval_smolvla.sh`로 했나요? `--seeds-dir`, `--horizons`, `--device`를 쓰지 않았고, 추론 설정은 기본값이었나요?
- 시범은 기준과 같은 500개(task당 50, seed 0부터)이고, 학습 seed는 1000이었나요?
- 다르면 `models/<이름>/README.md`에 적어 주세요.
