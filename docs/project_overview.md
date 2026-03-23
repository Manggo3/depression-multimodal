# 项目总览

本项目为多模态情绪识别工程，当前重点在 `pose` 模态的骨骼序列情绪识别。

当前 pose 模态已经完成两条实验线：

- 小骨骼数据集 `Kinematic Actors Emotions`
  当前最优为 `BiLSTM + ST-GCN` 无泄漏 `stacking`
  目录：`experiments/pose/stacking_clean_result`
- `IEMOCAP Session5`
  当前最优单模型为 `ST-GCN`
  目录：`experiments/pose/session5_emotion_stgcn_session5`

核心结论：

- 在专门的骨骼情绪数据上，融合方案提升明显。
- 在对话表演场景的 `Session5` 上，骨骼单模态效果明显更弱，且简单融合未超过 `ST-GCN`。
