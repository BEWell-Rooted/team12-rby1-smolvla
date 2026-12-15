# lightwheel_rby1_transfer 변경분 (12조)

- 원본 레포: https://github.com/cailab-hy/lightwheel_rby1_transfer
- 기준 commit (main): `6e869d5c95341c740e38fa8bebcc658bfaa6c64f`
- 우리 브랜치 `team12-project` 마지막 commit: `c81c6006256b86f8a6f2ae47fabb1d1959c8a064` (로컬 브랜치)
- 변경: 새 파일 6개, 848줄. 기존 파일은 고치지 않았다 (평가 스크립트, 환경, 오라클, 학습 스크립트 모두 원본 그대로).

| 파일 | 내용 | 쓰인 조건 |
| --- | --- | --- |
| `vla_lab/scripts/collect_oracle_var.py`, `vla_lab/collect_oracle_var.sh` | 원본 수집기를 그대로 부르고 T4 서랍 당김 거리만 바꾼다 (`--t4-pull`) | A |
| `vla_lab/scripts/residual_rl.py`, `vla_lab/residual_rl.sh` | 고정한 SmolVLA 위의 손끝 잔차 RL (train / check / record), 고정 xy 보정 기록 (`record --scripted-xy`) | R, R′ |
| `vla_lab/scripts/collect_oracle_grasp.py`, `vla_lab/collect_oracle_grasp.sh` | 물체 파지 뒤 확인 구간 (`--check`), 일부러 비켜 닫고 다시 잡기 (`--regrasp`) | N, G |

## 적용

```bash
cd ~/lightwheel_rby1_transfer
git checkout 6e869d5
git apply <이 폴더>/team12-project.patch
```

`files/` 에는 같은 파일의 사본이 원래 경로 구조로 들어 있다.
