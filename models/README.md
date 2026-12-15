# 모델 가중치

가중치(`pretrained_model` 폴더, 약 865MB)는 `models/<이름>/pretrained_model/`에 Git LFS로 올린다(`.gitattributes`: `models/**/*.safetensors`). 올리는 방법은 [`../UPLOAD_GUIDE.md`](../UPLOAD_GUIDE.md)에 있다.

| 조건 | 학습 step | 가중치 폴더 | `model.safetensors` md5 | 학습 명령 | 올린 사람 |
| --- | --- | --- | --- | --- | --- |
| 10만 step (경한) | 100,000 | 올리지 않음 (최종 모델만 제출, 브랜치 `kyunghan`에 있음) | `1ccffe520621153cf6fdba3a83e5195b` | `./vla_lab/train_smolvla.sh --steps=100000 --policy.scheduler_decay_steps=100000 --save_freq=50000` (실제로는 `train_smolvla.py`를 직접 불러 메모리 상한만 15.0) | 김경한 (브랜치 `kyunghan`) |
| FP32 (준성) | 25,000 | 올리지 않음 (최종 모델만 제출, 브랜치 `junsung`에 있음) | `7c149eb70d247f4b7fac28656b7c821d` | 브랜치 `junsung`의 `changes.patch` | 오준성 (브랜치 `junsung`) |
| **W 파지 프레임 가중 학습 (최종)** | 100,000 | `W_graspweight3_100k/pretrained_model/` | `80001f7fc23b54dbf210efe50bd3696a` | `OUT=<폴더> training/train_variant.sh --grasp-weight 3` | 박형근 |
| P 파지 자세 예측 보조 학습 | 100,000 | 올리지 않음 (최종 모델만 제출) | — | `OUT=<폴더> training/train_variant.sh --foresight-coef 0.1` | 박형근 |

팀원은 자기 폴더(`models/<이름>/`)에 올리고, 이 표는 형근이 PR을 합친 뒤 고친다. 최종 모델은 **W 파지 프레임 가중 학습**이다. 학습 때 쓴 설정 전체는 [`W_graspweight3_100k/variant.json`](W_graspweight3_100k/variant.json)과 `pretrained_model/train_config.json`에 있다.
