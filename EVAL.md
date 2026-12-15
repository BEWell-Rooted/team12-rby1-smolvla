# 평가 명령 — 12조 최종 모델

- 최종 모델: `<TODO: 조건 이름>` (`lerobot/smolvla_base`에서 시작, 학습 seed 1000, 마지막 체크포인트)
- `model.safetensors` md5: `<TODO>`
- 평가 코드: 수업 레포 `lightwheel_rby1_transfer`의 원본 `eval_smolvla.sh` 그대로. 추가 패키지와 코드 변경이 필요 없다.
- 추론 설정: 기본값 (바꾼 인자 없음)

## 1) 최종 모델 내려받기 (`pretrained_model` 폴더 하나, Git LFS)

```bash
git lfs install
git clone https://github.com/BEWell-Rooted/team12-rby1-smolvla.git
# 최종 모델 폴더: team12-rby1-smolvla/models/<TODO: 최종 모델 폴더>/pretrained_model
md5sum team12-rby1-smolvla/models/<TODO>/pretrained_model/model.safetensors   # <TODO: md5> 와 같아야 함
```

## 2) 평가 (공개 seed 100000~100049, task당 50회)

```bash
cd ~/lightwheel_rby1_transfer
./vla_lab/eval_smolvla.sh \
    --policy-path <clone 위치>/team12-rby1-smolvla/models/<TODO: 최종 모델 폴더>/pretrained_model \
    --output ~/vla_lab_runs/eval_team12
```

## 우리 결과 (위와 같은 명령)

- 합계: `<TODO>` / 500, task별 성공 수: `<TODO>`
- 잰 곳: `<TODO>`
- 평가 VRAM (프로세스별 nvidia-smi 최대): `<TODO>` MiB
