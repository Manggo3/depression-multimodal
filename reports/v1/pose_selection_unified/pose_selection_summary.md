# 姿态模态阶段性统一汇报摘要

## 当前口径

- 主 benchmark：`IEMOCAP Session5`
- 补充 benchmark：`Kinematic Actors Emotions`
- 当前正式比较 backbone：`BiLSTM`、`ST-GCN`、`2s-AGCN / AAGCN`、`CTR-GCN`
- 阶段三定位：`BEAT warm-start`，不与当前主表混排

## 当前最关键结论

- `Kinematic` 上当前仍是 `ST-GCN` 最强，说明在干净、理想化骨架数据上，现有主基线并没有被新 backbone 稳定超过。
- `Session5` 上如果只看单次最好分，`CTR-GCN` 更容易冲高；但进入 `5 seed` 后，`AGCN` 的平均 `F1 / UAR` 更高，而且波动更小。
- 按“主 benchmark 优先 + 均值 + 稳定性”选型，当前姿态模态的暂时主推荐候选是 `AGCN`，而 `ST-GCN` 仍保留为工程连续性最好的稳定基线。

## Session5 repeated-seed（5 seed）

- `AGCN`：`ACC 0.4518 ± 0.0997` / `F1 0.3737 ± 0.0764` / `UAR 0.4701 ± 0.0483`
- `CTR-GCN`：`ACC 0.4554 ± 0.1350` / `F1 0.3559 ± 0.1172` / `UAR 0.4579 ± 0.1371`

## Session5 body-part ablation（首轮 ST-GCN）

- `best UAR`：`Upper body`，`UAR 0.4853`
- `best ACC / F1`：`Torso + arms`，`ACC 0.4777` / `F1 0.3629`
- 当前初步信号：
  - 相比 `Full shared21`，收敛到上半身相关子集后，指标有明显变化，说明下半身并不是当前主线的主要信息源。
  - `No head` 明显最差，说明当前粗粒度头部姿态仍有贡献。
  - `Torso + arms` 的 `ACC / F1` 当前最好，而 `Upper body` 的 `UAR` 更高，后续需要 repeated-seed 进一步复核。

- `5 run` 复核后：
  - `Upper body`：`ACC mean 0.2598 ± 0.0356` / `UAR mean 0.3702 ± 0.0797`
  - `Torso + arms`：`ACC mean 0.3308 ± 0.1244` / `UAR mean 0.3752 ± 0.0388`

  - `Upper no hands`：`ACC mean 0.3361 ± 0.0470` / `UAR mean 0.3700 ± 0.0473`

  - `Full shared21`：`UAR mean 0.3065 ± 0.0452`
  - `No head`：`UAR mean 0.3221 ± 0.0427`



## 阶段三 warm-start dry-run（技术验证）

- 这部分不是正式 `BEAT` 迁移结果，而是用 pseudo-`BEAT` 小样本验证阶段三主流程已经可跑。
- 两个 backbone 都已完成：
  - `source pretrain`
  - `target scratch`
  - `target warm-start`
- `AGCN` dry-run：`warm_minus_scratch = ACC 0.000000 / F1 0.000000 / UAR 0.000000`
- `CTR-GCN` dry-run：`warm_minus_scratch = ACC 0.333333 / F1 0.179130 / UAR 0.166667`

- 当前可用结论：
  - `AGCN` 的 dry-run 没有显示出增益；
  - `CTR-GCN` 的 dry-run 在 quick validation 子集上出现了正向增益；
  - 这只能说明两个 backbone 对 warm-start 的敏感性可能不同，不能替代真实 `BEAT` 正式实验。


## 产物

- 汇总表：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\pose_selection_summary.csv`
- 图 1：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\pose_kinematic_scores.png`
- 图 2：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\pose_session5_scores.png`
- 图 3：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\pose_session5_stability.png`
- 图 4：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\pose_session5_per_seed.png`
- 图 5：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\pose_session5_bodypart_ablation.png`
- 阶段三状态：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\stage3_status\stage3_status.md`
- 外部迁移数据检查：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\stage3_status\external_transfer_readiness.md`
- 总目标状态：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\goal_status\pose_goal_status.md`

## 下一步

1. 若 `BEAT` 数据就绪，优先做真实 `AGCN from scratch vs AGCN warm-start`，再复核 `CTR-GCN`。
2. 若短期先做汇报，则以 `Session5 + 5 seed` 作为姿态模态主证据，`Kinematic` 作为补充佐证，`warm-start dry-run` 只作为阶段三技术验证附加说明。
