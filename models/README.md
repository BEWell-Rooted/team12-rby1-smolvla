# 모델 가중치

가중치(`pretrained_model` 폴더, 약 865MB)는 `models/<이름>/pretrained_model/`에 Git LFS로 올린다(`.gitattributes`: `models/**/*.safetensors`). 올리는 방법은 [`../UPLOAD_GUIDE.md`](../UPLOAD_GUIDE.md)에 있다.

| 조건 | 학습 step | 가중치 폴더 | `model.safetensors` md5 | 학습 명령 | 올린 사람 |
| --- | --- | --- | --- | --- | --- |
| 10만 step (경한) | 100,000 | `kyunghan_100k/pretrained_model/` | `<TODO: 경한>` | `<TODO: 경한>` ([`kyunghan_100k/`](kyunghan_100k/)) | 김경한 (브랜치 `kyunghan`) |
| FP32 (준성) | 25,000 | `junsung_fp32/pretrained_model/` | `<TODO: 준성>` | `<TODO: 준성>` ([`junsung_fp32/`](junsung_fp32/)) | 오준성 (브랜치 `junsung`) |
| W 잡는 순간 가중 | 100,000 | `W_graspweight3_100k/pretrained_model/` (`<TODO>`) | `<TODO>` | `OUT=<폴더> training/train_variant.sh --grasp-weight 3` | 박형근 |
| P 잡을 자세 미리 맞히기 | 100,000 | `P_foresight01_100k/pretrained_model/` (`<TODO>`) | `<TODO>` | `OUT=<폴더> training/train_variant.sh --foresight-coef 0.1` | 박형근 |

팀원은 자기 폴더(`models/<이름>/`)에 올리고, 이 표는 형근이 PR을 합친 뒤 고친다. 최종 모델은 루트 [`README.md`](../README.md)의 "최종 모델" 표에 적는다.
