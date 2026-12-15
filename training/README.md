# W·P 변형 학습

`train_variants.py`는 lerobot-train과 같은 인자로 SmolVLA를 학습하면서 손실만 바꾼다. 저장되는 모델 구조와 파일은 원본과 같아서 원본 `eval_smolvla.sh`로 그대로 평가된다.

| 조건 | 명령 | 바뀌는 것 |
| --- | --- | --- |
| W | `OUT=<폴더> DATASET_ROOT=<병합 폴더> training/train_variant.sh --grasp-weight 3` | 닫힘 전 50 step ~ 닫힘 뒤 10 step 표본(전체의 21.8%)의 손실 ×3 |
| P | `OUT=<폴더> DATASET_ROOT=<병합 폴더> training/train_variant.sh --foresight-coef 0.1` | 다음 닫힘 때의 팔 관절 변화를 맞히는 보조 MLP(720→256→14) 손실 ×0.1. 저장 모델에는 들어가지 않음 |

공통 인자는 `smolvla_base`, batch 16, seed 1000, 100,000 step, cosine 감소 100,000, 학습 VRAM 상한 7.5GB다. `env.sh`의 conda env 이름과 수업 레포 경로(`LW`)는 각자 환경에 맞게 바꾼다.
