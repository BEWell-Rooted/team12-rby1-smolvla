# 모델 가중치

GitHub에는 100MB가 넘는 파일을 올리지 않는다. 가중치(`pretrained_model` 폴더, 약 865MB)는 외부에 두고 여기에 주소와 md5만 적는다. 올리는 방법은 [`../UPLOAD_GUIDE.md`](../UPLOAD_GUIDE.md)에 있다.

| 조건 | 학습 step | 가중치 주소 | `model.safetensors` md5 | 학습 명령 | 올린 사람 |
| --- | --- | --- | --- | --- | --- |
| 10만 step (경한) | 100,000 | `<TODO: 경한>` | `<TODO: 경한>` | `<TODO: 경한>` | 김경한 |
| W 잡는 순간 가중 | 100,000 | `<TODO>` | `<TODO>` | `OUT=<폴더> training/train_variant.sh --grasp-weight 3` | 박형근 |
| P 잡을 자세 미리 맞히기 | 100,000 | `<TODO>` | `<TODO>` | `OUT=<폴더> training/train_variant.sh --foresight-coef 0.1` | 박형근 |

최종 모델은 루트 [`README.md`](../README.md)의 "최종 모델" 표에 적는다.
