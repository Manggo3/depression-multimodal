# Pose 模块说明

## 目标

- 提取人体姿态关键点（MediaPipe Pose）
- 基于骨骼序列做情绪识别（BiLSTM / ST-GCN / AGCN / CTR-GCN / 融合）

## 主要脚本

| 类别 | 脚本 | 说明 |
|---|---|---|
| 推理 | `infer/pose.py` | 单帧/序列推理 |
| 基准测试 | `infer/benchmark_pose_model.py` | 提取器对比 |
| 序列提取 | `data/extract_sequence.py` | 视频 → 骨骼序列 |
| 训练 | `models/train_bilstm.py` | BiLSTM 训练 |
| 训练 | `models/train_stgcn.py` | ST-GCN 训练 |
| 训练 | `models/train_agcn.py` | 2s-AGCN 训练 |
| 训练 | `models/train_ctrgcn.py` | CTR-GCN 训练 |
| 评估 | `eval/eval_bilstm.py` | BiLSTM 评估 |
| 评估 | `eval/eval_stgcn.py` | ST-GCN 评估 |
| 评估 | `eval/eval_agcn.py` | AGCN 评估 |
| 评估 | `eval/eval_ctrgcn.py` | CTR-GCN 评估 |
| 融合推理 | `infer/pose_emotion_fusion.py` | BiLSTM + ST-GCN 融合 |
| 汇总 | `tools/summarize_experiments.py` | 结果汇总 |

## 常用命令

### 提取 Session5 骨骼

```bash
python src/pose/data/extract_sequence.py \
  --manifest-csv datasets/iemocap/manifests/video_session5.csv \
  --out-dir experiments/pose/data/session5_skeleton \
  --mode 4class --target-fps 15 --max-frames 256
```

### 转换 BVH 骨骼

```bash
python scripts/data/kinematic_bvh_to_manifest.py \
  --raw-dir datasets/kinematic_actors_emotions/raw \
  --out-dir experiments/pose/data/kinematic_actors_skeleton \
  --mode 4class --target-fps 15 --max-frames 256
```

### 训练 ST-GCN

```bash
python src/pose/models/train_stgcn.py \
  --manifest-csv experiments/pose/data/session5_skeleton/skeleton_manifest.csv \
  --out-dir experiments/pose/baseline/session5_emotion_stgcn_tuned \
  --seq-len 96 --epochs 18 --batch-size 16 --lr 3e-4 --seed 42
```

### 训练 AGCN

```bash
python src/pose/models/train_agcn.py \
  --manifest-csv experiments/pose/data/session5_skeleton_shared21/skeleton_manifest.csv \
  --out-dir experiments/pose/backbone/session5_shared21_agcn \
  --seq-len 96 --epochs 10 --batch-size 16 --seed 42
```

## 当前最优结果

### Kinematic Actors Emotions（补充 benchmark）

| 模型 | ACC | Macro-F1 | UAR | 位置 |
|---|---|---|---|---|
| BiLSTM | 0.5280 | 0.4968 | 0.5284 | `experiments/pose/baseline/` |
| ST-GCN | 0.5760 | 0.5768 | 0.5964 | `experiments/pose/baseline/` |
| BiLSTM + ST-GCN stacking | 0.6047 | 0.6098 | 0.6048 | `experiments/pose/fusion/` |

### IEMOCAP Session5（主 benchmark，5 seed 均值）

| 模型 | ACC | F1 | UAR | 位置 |
|---|---|---|---|---|
| BiLSTM | 0.2321 | 0.2351 | 0.4382 | `experiments/pose/baseline/` |
| ST-GCN | 0.2768 | 0.2499 | 0.3840 | `experiments/pose/baseline/` |
| AGCN（5 seed） | 0.4518 ± 0.0997 | 0.3737 ± 0.0764 | 0.4701 ± 0.0483 | `experiments/pose/backbone/` |
| CTR-GCN（5 seed） | 0.4554 ± 0.1350 | 0.3559 ± 0.1172 | 0.4579 ± 0.1371 | `experiments/pose/backbone/` |

## 骨架体系

- **原始 33 点**：MediaPipe Pose 默认输出
- **shared21**：统一关键点子集（21 点），解决训练骨架与部署骨架不一致问题
- 消融实验子集：`upper_body`、`upper_body_no_hands`、`torso_arms`、`no_head`
