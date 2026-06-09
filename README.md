# 抑郁症项目 — 多模态情绪识别 Benchmark 选型

## 项目目标

本项目面向**四模态情绪识别**（pose / audio / text / face），目标是在公共数据集上对比现有成熟模型，选出每个模态的最优模型，最终输出一份**工程性选型报告**（含丰富图表和数据支撑）。

选出的模型将直接用于 `depression-system`（多模态问诊系统）。

## 四模态当前状态

| 模态 | 候选模型数 | 主 Benchmark | 状态 | 主推荐 |
|---|---|---|---|---|
| **text** | 7 | EmotionTalk text | ✅ 四阶段完成 | `Johnson8187/Chinese-Emotion` |
| **audio** | 4 | EmotionTalk audio + CSEMOTIONS | ✅ 四阶段完成 | `emotion2vec_plus_large` |
| **face** | 5~8 | EmotionTalk video frames + FER2013 | 🚧 阶段 2 部分完成 | `onnx_fer_resnet18`（暂定） |
| **pose** | 5 | IEMOCAP Session5 + Kinematic Actors | 🚧 阶段二进行中 | `AGCN`（暂定，5 seed 均值） |

详细方案见 `docs/` 下各模态的「测试对比解决方案」。

## 目录结构

```text
.
├── src/                         # 各模态源码
│   ├── pose/                    #   骨骼（data, infer, models, eval, tools）
│   ├── audio/                   #   音频
│   ├── text/                    #   文本
│   └── face/                    #   面部
│
├── scripts/                     # 工具脚本（按职责分组）
│   ├── data/                    #   数据准备（manifest 生成、格式转换）
│   ├── benchmark/               #   实验运行（训练、评测）
│   ├── report/                  #   报告生成（汇总、对比、可视化）
│   ├── export/                  #   模型导出
│   └── utils/                   #   工具（状态检查、验证）
│
├── experiments/                 # 实验结果
│   ├── pose/                    #   骨骼实验（data/baseline/backbone/ablation/fusion/transfer）
│   ├── audio/                   #   音频实验
│   ├── text/                    #   文本实验
│   └── face/                    #   面部实验
│
├── datasets/                    # 数据集（manifest 被追踪，原始数据被忽略）
│   ├── iemocap/
│   ├── csemotions/
│   ├── emotiontalk/
│   └── kinematic_actors_emotions/
│
├── docs/                        # 文档与汇报
│   ├── project_overview.md      #   项目总览
│   ├── experiment_protocol.md   #   实验规范
│   ├── data_preparation.md      #   数据准备
│   ├── v1/                      #   v1 归档（被导师质疑的旧报告）
│   └── v2/                      #   v2 工作
│       ├── 文本/                #     文本方案 + 产出
│       ├── 语音/                #     语音方案 + 产出
│       ├── 面部/                #     面部方案 + 产出
│       └── 姿态/                #     姿态方案 + 清单 + 产出
```

## 快速开始

### 环境配置

| 模态 | Conda 环境 | Python | 说明 |
|---|---|---|---|
| pose | `lq_fptan` | 3.10 | PyTorch 2.5.1 + CUDA 12.4 |
| audio | `audio_env` | — | torch, torchaudio, transformers, funasr |
| text | （共用） | — | transformers |
| face | `face310` | 3.10 | onnxruntime, opencv-python |

### Pose 模态

```bash
conda activate lq_fptan

# 提取骨骼序列
python src/pose/data/extract_sequence.py \
  --manifest-csv datasets/iemocap/manifests/video_session5.csv \
  --out-dir experiments/pose/data/session5_skeleton \
  --mode 4class --target-fps 15 --max-frames 256

# 训练 ST-GCN
python src/pose/models/train_stgcn.py \
  --manifest-csv experiments/pose/data/session5_skeleton/skeleton_manifest.csv \
  --out-dir experiments/pose/baseline/session5_emotion_stgcn_tuned \
  --seq-len 96 --epochs 18 --batch-size 16 --seed 42
```

### Audio 模态

```bash
conda activate audio_env

# 基准测试
python src/audio/benchmark_audio_model.py \
  --manifest-csv datasets/emotiontalk/manifests/audio_emotiontalk_4class_test.csv \
  --out-dir experiments/audio/emotiontalk_test_benchmark
```

### Text 模态

```bash
# 基准测试
python src/text/benchmark_text_model.py \
  --manifest-csv datasets/emotiontalk/manifests/text_emotiontalk_3class_test.csv \
  --out-dir experiments/text/emotiontalk_3class_benchmark_test
```

### Face 模态

```bash
conda activate face310

# 基准测试
python src/face/benchmark_face_model.py \
  --manifest-csv datasets/emotiontalk/manifests/face_emotiontalk_4class_test_1f.csv \
  --out-dir experiments/face/emotiontalk_1f
```

## 核心指标

| 模态 | 主指标 | 说明 |
|---|---|---|
| all | ACC, Macro-F1, UAR | 分类精度 |
| audio | RTF | 实时因子（<1 表示快于实时） |
| face | 人脸检测覆盖率 | 检测到人脸的帧占比 |
| all | 单条推理时延, 显存占用 | 工程部署参考 |

## 与 depression-system 的关系

本项目是 **Benchmark 选型项目**，负责模型对比和选型。
`depression-system` 是 **系统集成项目**，负责将选出的模型接入多模态问诊系统。

选型完成后，模型通过 ONNX 导出 → depression-system 接入。
