# 抑郁症项目（多模态情绪识别）
好的，给团队一个最简接入规则；不过在此之前，我发现函数名、模型名、文件名等，是否需要风格统一一下，这样更规范、更清晰

本项目包含四个模态：`pose`、`audio`、`text`、`face`。
当前已经完成的重点主线是骨骼序列提取、骨骼情绪识别，以及 `BiLSTM + ST-GCN` 的融合实验。

## 目录结构

```text
.
├─ src/
│  ├─ pose/
│  │  ├─ infer/
│  │  ├─ data/
│  │  ├─ models/
│  │  ├─ eval/
│  │  └─ tools/
│  ├─ audio/
│  ├─ text/
│  └─ face/
├─ datasets/
│  ├─ iemocap/
│  │  ├─ raw/Session5/
│  │  └─ manifests/
│  └─ ravdess/
├─ experiments/
├─ scripts/
├─ docs/
└─ reports/
```

## Pose 快速开始

1. 提取 `Session5` 骨骼序列

```bash
python src/pose/data/extract_sequence.py --manifest-csv datasets/iemocap/manifests/video_session5.csv --out-dir experiments/pose/session5_skeleton --mode 4class --target-fps 15 --max-frames 256
```

2. 转换 PhysioNet 的 BVH 骨骼数据

```bash
python scripts/kinematic_bvh_to_manifest.py --raw-dir datasets/kinematic_actors_emotions/raw --out-dir experiments/pose/kinematic_actors_skeleton --mode 4class --target-fps 15 --max-frames 256
```

3. 训练 `ST-GCN`

```bash
python src/pose/models/train_stgcn.py --manifest-csv experiments/pose/session5_skeleton/skeleton_manifest.csv --out-dir experiments/pose/session5_emotion_stgcn_tuned --seq-len 96 --epochs 18 --batch-size 16 --lr 3e-4 --dropout 0.45 --weight-decay 5e-4 --val-ratio 0.2 --seed 42
```

4. 训练 `BiLSTM`

```bash
python src/pose/models/train_bilstm.py --manifest-csv experiments/pose/session5_skeleton/skeleton_manifest.csv --out-dir experiments/pose/session5_emotion_bilstm --seq-len 96 --epochs 30 --batch-size 16 --hidden-dim 96 --dropout 0.5 --lr 3e-4 --weight-decay 1e-4 --label-smoothing 0.05 --early-stop-patience 8 --val-ratio 0.2 --seed 42 --feature-mode joint
```

## Pose 当前最优结果

### 1. Kinematic Actors Emotions

- 当前最优方案：`BiLSTM + ST-GCN` 无泄漏 `stacking`
- 结果目录：`experiments/pose/stacking_clean_result`
- 融合器权重：`experiments/pose/stacking_clean_result/stacking_model.pt`
- 基模型目录：
  `experiments/pose/stacking_base_bilstm`
  `experiments/pose/stacking_base_stgcn`
- 最终指标：`ACC 0.7791 / Macro-F1 0.7809 / UAR 0.7852`

### 2. IEMOCAP Session5

- 当前最优单模型：`ST-GCN`
- 结果目录：`experiments/pose/session5_emotion_stgcn_session5`
- 对比结果目录：
  `experiments/pose/session5_emotion_bilstm_session5`
  `experiments/pose/session5_fusion_equal`
- 结论：`ST-GCN > BiLSTM`，但简单等权融合没有超过 `ST-GCN`

## 数据集对比结论

- `Kinematic Actors Emotions` 更接近“专门通过身体动作表达情绪”的骨骼数据，骨骼信号更强。
- `IEMOCAP Session5` 属于多模态情绪对话场景，情绪信息更多分布在语音、文本、表情和语境中，单看骨骼更难。
- 因此，同样的骨骼模型和融合策略在两个数据集上的表现会出现明显差异。

## Session5 备注

- `Session5` 原始骨骼清单中的 `seq_path` 指向旧目录。
- 本轮训练和评估请使用修正后的清单：
  `experiments/pose/session5_skeleton/skeleton_manifest_fixed.csv`
