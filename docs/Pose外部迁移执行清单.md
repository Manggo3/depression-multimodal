# Pose 外部迁移执行清单

## 目标

把当前 `AGCN / CTR-GCN` 在 IEMOCAP Session5 上的姿态情绪识别，从“动作识别骨架 backbone 直接迁移”推进到“使用更贴近对话场景的外部姿态语料做 warm-start 再迁移”。

当前本项目已有：

- 外部数据就绪检查脚本
- `BEAT BVH -> shared21 manifest` 转换脚本
- `source pretrain -> target scratch -> target warm-start` 全流程脚本
- dry-run 技术验证结果

当前真正缺的是：**真实 BEAT / iMiGUE 原始姿态数据尚未放入项目目录**。

## 当前可信基线

- `AGCN`：`Acc=0.4518 / F1=0.3737 / UAR=0.4701`
- `CTR-GCN`：`Acc=0.4554 / F1=0.3559 / UAR=0.4579`

结论：

- 继续只在 `ST-GCN / AGCN / CTR-GCN` 家族内部换名字，提升空间有限
- 真正有希望抬高姿态结果的路线，是**更换更合适的 source data**

## 为什么优先 BEAT

- `BEAT` 是对话/语音驱动的人体动作数据，场景比动作识别数据更接近问诊对话
- 项目里现成脚本已经优先支持 `BEAT`
- `iMiGUE` 可以作为备选，但当前 orchestration 还没接通

## 目录要求

将真实 BEAT 原始 `.bvh` 文件放到项目 `datasets/` 下，推荐以下结构之一：

```text
datasets/
  BEAT/
    ...
  beat/
    ...
```

脚本会自动扫描 `datasets/` 下是否存在可用原始 BVH。

## 第 1 步：检查外部数据是否就绪

```powershell
D:\Software\Anaconda3\envs\lq_multiEmo\python.exe `
  D:\LQ\pythonProject\抑郁症项目\scripts\utils\check_pose_external_transfer_readiness.py
```

输出文件：

- `experiments/pose/stage3_status/external_transfer_readiness.json`
- `experiments/pose/stage3_status/external_transfer_readiness.md`

期望看到：

- `BEAT` 状态从 `missing` 变为 `raw_bvh_ready`

## 第 2 步：先做只检查，不开训练

```powershell
D:\Software\Anaconda3\envs\lq_multiEmo\python.exe `
  D:\LQ\pythonProject\抑郁症项目\scripts\benchmark\run_pose_external_transfer_pipeline.py `
  --dataset beat `
  --model agcn `
  --check-only
```

如果 ready，会打印：

```text
[READY] dataset=beat path=...
```

## 第 3 步：跑 AGCN 的真实 BEAT warm-start

```powershell
D:\Software\Anaconda3\envs\lq_multiEmo\python.exe `
  D:\LQ\pythonProject\抑郁症项目\scripts\benchmark\run_pose_external_transfer_pipeline.py `
  --dataset beat `
  --model agcn `
  --languages chinese `
  --scenarios speech conversation `
  --target-fps 15 `
  --max-frames 256 `
  --source-epochs 10 `
  --target-epochs 10 `
  --batch-size 16 `
  --seed 42
```

产物位置：

- `datasets/beat_transfer_meta/beat_chinese_file_info.csv`
- `experiments/pose/beat_chinese_shared21/`
- `experiments/pose/warmstart/agcn_from_beat/`
- `experiments/pose/warmstart/agcn_from_beat/agcn_warmstart_summary.csv`

## 第 4 步：跑 CTR-GCN 的真实 BEAT warm-start

```powershell
D:\Software\Anaconda3\envs\lq_multiEmo\python.exe `
  D:\LQ\pythonProject\抑郁症项目\scripts\benchmark\run_pose_external_transfer_pipeline.py `
  --dataset beat `
  --model ctrgcn `
  --languages chinese `
  --scenarios speech conversation `
  --target-fps 15 `
  --max-frames 256 `
  --source-epochs 10 `
  --target-epochs 10 `
  --batch-size 16 `
  --seed 42
```

产物位置：

- `experiments/pose/warmstart/ctrgcn_from_beat/`
- `experiments/pose/warmstart/ctrgcn_from_beat/ctrgcn_warmstart_summary.csv`

## 第 5 步：如何判定是否真的提升

至少比较三组结果：

1. `scratch AGCN`
2. `BEAT warm-start AGCN`
3. `scratch CTR-GCN`
4. `BEAT warm-start CTR-GCN`

优先看：

- `Macro-F1`
- `UAR`
- 各类别是否更均衡，尤其是 `sad / happy`

判定标准建议：

- 若 warm-start 相对 scratch 的 `Macro-F1` 提升 `>= 0.03`，可认为有实质增益
- 若 `UAR` 同时提升，说明不是只靠偏向某一大类换来的假提升
- 若只有 `Accuracy` 升高但 `Macro-F1 / UAR` 不升，不能作为主结论

## 低成本试跑方案

若先只想验证流程无误，可使用小样本参数：

```powershell
D:\Software\Anaconda3\envs\lq_multiEmo\python.exe `
  D:\LQ\pythonProject\抑郁症项目\scripts\benchmark\run_pose_external_transfer_pipeline.py `
  --dataset beat `
  --model ctrgcn `
  --source-max-train-samples 128 `
  --source-max-val-samples 64 `
  --target-max-train-samples 128 `
  --target-max-val-samples 64 `
  --source-epochs 3 `
  --target-epochs 3 `
  --batch-size 8
```

这只能用于检查链路，不可写进正式结论。

## 当前阻塞点

- 项目里还没有真实 `BEAT` 原始 BVH 数据
- `iMiGUE` 的 orchestration 还未接通，不适合作为第一优先
- 因此姿态要想进一步接近导师预期，下一步不是换模型名，而是**先把真实 BEAT 数据接入并跑完 warm-start 对比**

## 建议写法

如果当前还拿不到真实 BEAT，可在论文/报告里明确写：

- 当前姿态主结果采用 `IEMOCAP Session5 repeated-seed`
- 已完成外部迁移训练管线与 dry-run 验证
- 已确认下一步最合理的提升路线为 `BEAT -> AGCN/CTR-GCN warm-start -> IEMOCAP`
- 当前未继续声称“再换一个动作识别模型就能显著提升”，避免不成立的承诺
