# 姿态阶段三状态摘要

- 当前状态：`technical_validation_completed`
- 真实 `BEAT` 正式迁移：`未完成`
- 当前源域：`pseudo-BEAT built from Kinematic Actors Emotions`

## Dry-Run Delta

- `AGCN`：`ACC 0.000000 / F1 0.000000 / UAR 0.000000`
- `CTR-GCN`：`ACC 0.333333 / F1 0.179130 / UAR 0.166667`

## Artifacts

- comparison csv: `D:\LQ\pythonProject\抑郁症项目\experiments\pose\warmstart_dryrun_comparison.csv`
- delta chart: `D:\LQ\pythonProject\抑郁症项目\experiments\pose\stage3_status\warmstart_dryrun_deltas.png`
- status json: `D:\LQ\pythonProject\抑郁症项目\experiments\pose\stage3_status\stage3_status.json`

## Interpretation

- 这里只能说明阶段三的主流程已经可运行。
- `CTR-GCN` 在 tiny pseudo-source 下出现正向 delta，值得在真实 `BEAT` 上复核。
- `AGCN` 当前 dry-run 未显示增益，不等于正式迁移无效。