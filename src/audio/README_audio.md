# Audio 模块说明

## 目标

在同一批音频上比较语音情绪识别模型效果与速度。

## 关键脚本

| 脚本 | 说明 |
|---|---|
| `audio.py` | 实时/文件推理 |
| `benchmark_audio_model.py` | 多模型基准测试 |
| `run_audio_benchmark_with_labels.py` | 带标签的基准测试（支持多数据集） |

## 候选模型

| 模型 | 来源 | 显存 | 说明 |
|---|---|---|---|
| `emotion2vec_plus_large` | iic/FunASR | 626 MB | **主推荐**，跨数据集最稳 |
| `emotion2vec_plus_base` | iic/FunASR | 358 MB | 轻量备选 |
| `sensevoice_small` | iic/FunASR | 893 MB | EmotionTalk ACC 最高但跨数据集不稳 |
| `superb/wav2vec2-base-superb-er` | huggingface | 361 MB | 英文训练，中文场景偏弱 |

## 常用命令

```bash
conda activate audio_env

# 实时推理
python src/audio/audio.py --list-devices
python src/audio/audio.py

# 文件推理
python src/audio/audio.py --audio-file "path/to/test.wav"

# 基准测试（单数据集）
python src/audio/benchmark_audio_model.py \
  --manifest-csv datasets/emotiontalk/manifests/audio_emotiontalk_4class_test.csv \
  --out-dir experiments/audio/emotiontalk_test_benchmark

# 基准测试（多数据集汇总）
python scripts/report/build_multidataset_summary.py
```

## 当前结果

### EmotionTalk test（1,560 样本）

| 模型 | ACC | F1 | RTF | 时延(s/条) |
|---|---|---|---|---|
| sensevoice_small | **0.7239** | 0.5225 | 0.0259 | 0.1186 |
| emotion2vec_plus_base | 0.6655 | 0.5564 | 0.0118 | 0.0539 |
| emotion2vec_plus_large | 0.6346 | **0.5589** | **0.0092** | **0.0420** |
| superb/wav2vec2-base-superb-er | 0.2994 | 0.2633 | 0.0502 | 0.2303 |

### CSEMOTIONS test（361 样本）

| 模型 | ACC | F1 | RTF |
|---|---|---|---|
| emotion2vec_plus_large | **0.6704** | **0.6698** | 0.0110 |
| emotion2vec_plus_base | 0.6260 | 0.6260 | 0.0105 |
| sensevoice_small | 0.5070 | 0.5067 | 0.0188 |

### 跨数据集排序（按 Avg F1）

| 排名 | 模型 | Avg F1 |
|---|---|---|
| 1 | emotion2vec_plus_large | **0.6144** |
| 2 | emotion2vec_plus_base | 0.5912 |
| 3 | sensevoice_small | 0.5146 |
| 4 | superb/wav2vec2 | 0.3593 |

## 输出位置

- `experiments/audio/{experiment}/`
  - `{dataset}_audio_benchmark_summary.csv`
  - `{dataset}_audio_benchmark_details.json`
