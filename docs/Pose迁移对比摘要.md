# Pose 迁移对比摘要

## 1. 目的

本页只回答一个问题：`Pose` 模态是否还有继续提升的空间，以及当前最该沿哪条路线提升。

结论先行：

- `AGCN` 仍是当前 `IEMOCAP Session5` 主 benchmark 的最佳 repeated-seed 结果
- 但若看“更适合导师意见的下一步提升路线”，当前更应优先推进 `CTR-GCN` 的真实情绪姿态迁移
- 原因不是 `CTR-GCN` 在 Session5 上绝对值最高，而是它在真实源数据 warm-start 中表现出**更稳定、可重复的迁移增益**

---

## 2. 当前主 benchmark 结果

来源文件：

- `experiments/pose/ablation/session5_repeated_seed_pilot/session5_repeated_seed_mean_std.csv`

| 模型 | Accuracy | Macro-F1 | UAR | 说明 |
|------|----------|----------|-----|------|
| AGCN（5 seed mean） | **0.4518** | **0.3737** | **0.4701** | 当前 Session5 主 benchmark 最优 |
| CTR-GCN（5 seed mean） | 0.4554 | 0.3559 | 0.4579 | Accuracy 略高，但 F1/UAR 低于 AGCN |

因此：

- 如果文档是在汇报“当前 Session5 上谁最好”，答案仍然是 `AGCN`
- 但这并不能说明 `AGCN` 是后续迁移学习最优 backbone

---

## 3. 真实迁移结果：Kinematic -> Session5

真实源数据：

- source：`kinematic_actors_emotions` shared21
- target：`IEMOCAP Session5` shared21

### 3.1 CTR-GCN repeated-seed（3 seeds）

来源文件：

- `experiments/pose/transfer/kinematic_real_ctrgcn_repeated/ctrgcn_transfer_repeated_seed_mean_std.csv`

按 `val_uar` 选 best epoch：

- scratch mean：`Acc=0.2257 / F1=0.1553 / UAR=0.3201`
- warm mean：`Acc=0.2880 / F1=0.1848 / UAR=0.3475`
- 平均增量：`Acc +0.0623 / F1 +0.0295 / UAR +0.0273`

按 `val_macro_f1` 选 best epoch：

- scratch mean：`Acc=0.2652 / F1=0.1805 / UAR=0.2487`
- warm mean：`Acc=0.3072 / F1=0.2370 / UAR=0.2585`
- 平均增量：`Acc +0.0421 / F1 +0.0565 / UAR +0.0098`

判断：

- `CTR-GCN` 的 warm-start 增益不是单个 seed 偶然现象
- 不管按 `UAR` 还是按 `F1` 选 best，平均结果都优于 scratch

### 3.2 AGCN repeated-seed（3 seeds）

来源文件：

- `experiments/pose/transfer/kinematic_real_agcn_repeated/agcn_transfer_repeated_seed_mean_std.csv`

按 `val_uar` 选 best epoch：

- scratch mean：`Acc=0.2758 / F1=0.2116 / UAR=0.2977`
- warm mean：`Acc=0.2301 / F1=0.1828 / UAR=0.3468`
- 平均增量：`Acc -0.0457 / F1 -0.0288 / UAR +0.0491`

按 `val_macro_f1` 选 best epoch：

- scratch mean：`Acc=0.2758 / F1=0.2116 / UAR=0.2977`
- warm mean：`Acc=0.3671 / F1=0.2292 / UAR=0.2991`
- 平均增量：`Acc +0.0912 / F1 +0.0175 / UAR +0.0014`

判断：

- `AGCN` 不是完全没有迁移收益
- 但它的收益模式明显更依赖“你用什么指标选 best epoch”
- 这说明它当前**迁移稳定性弱于 `CTR-GCN`**

---

## 4. 当前应如何写入正式报告

建议区分两层结论：

1. **当前 benchmark 结论**
   - `AGCN` 是 IEMOCAP Session5 repeated-seed 主结果最优模型

2. **后续提升主线结论**
   - 若目标是继续提高 Pose 模态，并回应“原生训练数据是否合适”的导师意见，应优先推进 `CTR-GCN + 更贴近对话情绪姿态的数据迁移`

这样写更严谨，因为它同时保留了：

- 现有最终数字
- 迁移实验的新证据
- 对导师“模型和训练数据是否匹配”的直接回应

---

## 5. 一句话结论

`Pose` 不是“完全没法再高”，而是**继续提升的关键不在继续横向换 action-GCN 名称，而在更合适的情绪/对话姿态源数据迁移；现阶段真实证据最支持的迁移 backbone 是 `CTR-GCN`。**
