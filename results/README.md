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
