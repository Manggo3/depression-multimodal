# Pose 模块说明

## 1. 目标

- 提取人体姿态关键点（MediaPipe Pose）
- 基于骨骼序列做情绪识别（BiLSTM / ST-GCN / 融合）

## 2. 主要脚本

- 推理：`src/pose/infer/pose.py`
- 基准测试：`src/pose/infer/benchmark_pose_model.py`
- 序列提取：`src/pose/data/extract_sequence.py`
- 训练（BiLSTM）：`src/pose/models/train_bilstm.py`
- 训练（ST-GCN）：`src/pose/models/train_stgcn.py`
- 评估（BiLSTM）：`src/pose/eval/eval_bilstm.py`
- 评估（ST-GCN）：`src/pose/eval/eval_stgcn.py`
- 结果汇总：`src/pose/tools/summarize_experiments.py`

## 3. 常用命令

提取 `Session5` 骨骼：

```bash
python src/pose/data/extract_sequence.py --manifest-csv datasets/iemocap/manifests/video_session5.csv --out-dir experiments/pose/session5_skeleton --mode 4class --target-fps 15 --max-frames 256
```

转换 PhysioNet BVH 骨骼：

```bash
python scripts/kinematic_bvh_to_manifest.py --raw-dir datasets/kinematic_actors_emotions/raw --out-dir experiments/pose/kinematic_actors_skeleton --mode 4class --target-fps 15 --max-frames 256
```

训练 PhysioNet BVH 上的 `BiLSTM`：

```bash
python src/pose/models/train_bilstm.py --manifest-csv experiments/pose/kinematic_actors_skeleton/skeleton_manifest.csv --out-dir experiments/pose/kinematic_actors_bilstm --seq-len 96 --epochs 30 --batch-size 16 --group-key actor --val-ratio 0.2
```

训练 `Session5` 上的 `ST-GCN`：

```bash
python src/pose/models/train_stgcn.py --manifest-csv experiments/pose/session5_skeleton/skeleton_manifest_fixed.csv --out-dir experiments/pose/session5_emotion_stgcn_session5 --seq-len 96 --epochs 18 --batch-size 16 --lr 3e-4 --dropout 0.45 --weight-decay 5e-4 --label-smoothing 0.05 --val-ratio 0.2 --seed 42
```

## 4. 输出位置

- 骨骼清单：`experiments/pose/*/skeleton_manifest.csv`
- 训练日志：`experiments/pose/*/history.csv`
- 最优模型：`experiments/pose/*/best_model.pt`
- 评估结果：`experiments/pose/*/eval/`

## 5. 当前推荐模型

- 小骨骼数据集 `Kinematic Actors Emotions` 的当前最优方案：
  `BiLSTM + ST-GCN` 无泄漏 `stacking`
- 结果目录：`experiments/pose/stacking_clean_result`
- 融合器权重：`experiments/pose/stacking_clean_result/stacking_model.pt`
- 基模型目录：
  `experiments/pose/stacking_base_bilstm`
  `experiments/pose/stacking_base_stgcn`
- 指标：`ACC 0.7791 / Macro-F1 0.7809 / UAR 0.7852`

## 6. 已验证结论

- 在 `Kinematic Actors Emotions` 上：
  `ST-GCN` 是最强单模型，融合后还能继续提升，无泄漏 `stacking` 效果最好。
- 在 `IEMOCAP Session5` 上：
  `ST-GCN` 仍然优于 `BiLSTM`，但简单等权融合没有超过 `ST-GCN`。
- 说明：
  骨骼情绪识别对数据分布非常敏感，小数据集上的最优融合结论不能直接等价迁移到 `Session5`。

## 7. Session5 说明

- `Session5` 原始骨骼清单中的 `seq_path` 指向旧目录，当前训练请使用：
  `experiments/pose/session5_skeleton/skeleton_manifest_fixed.csv`
- 本轮 `Session5` 对比结果目录：
  `experiments/pose/session5_emotion_bilstm_session5`
  `experiments/pose/session5_emotion_stgcn_session5`
  `experiments/pose/session5_fusion_equal`
