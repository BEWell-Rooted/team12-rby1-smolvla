# 평가 결과 원본

조건마다 폴더 하나를 만든다. 원본 `eval_smolvla.sh`가 만든 파일 중 아래 것만 넣는다(영상·npz는 넣지 않는다).

```
results/
  kyunghan_100k/        # 10만 step (경한)
    results.json
    failure_analysis.json   # 있으면
    eval_command.txt        # 실제로 친 평가 명령 그대로
    machine.txt             # GPU, 드라이버, 평가 날짜
  W_graspweight3_100k/
  P_foresight01_100k/
```

## 최종 모델 W (`W_graspweight3_100k/`)

- `results.json`: task별 성공 수와 값을 잰 기기. 합계 387/500.
- `per_seed.json`: (task, seed)마다 성공 여부와 기기, 순차·나눔 여부.
- `T1`~`T8`, `T10`: 그 task 값을 낸 평가의 `summary.json`과 `episodes.json` 원본.
- `eval_command.txt`, `machine.txt`: 실제 명령과 기기.
