<div align="center">

# Depression Multimodal · 四模态情绪识别

**面向抑郁症辅助问诊的模型评测、优化选型与工程交付**

![Status](https://img.shields.io/badge/Model%20Selection-Completed-2ea44f)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Jetson](https://img.shields.io/badge/NVIDIA-Jetson-76B900?logo=nvidia&logoColor=white)

[项目概述](#项目概述) · [模型选型](#模型选型) · [技术架构](#技术架构) · [工程交付](#工程交付)

</div>

---

## 项目概述

本项目服务于面向抑郁症的多模态智能交互问诊与调节系统，围绕文本、语音、面部表情和人体姿态四类情绪信息，开展公开数据集上的模型评测、适配分析、模型选型与嵌入式部署资产整理。

**项目状态：四模态评测与选型工作已完成，V4 评测报告及 Jetson 模型资产交付包已形成。** 本仓库负责算法评测与模型资产交接，下游整机应用、融合决策及目标硬件部署属于独立系统集成环节。

| 核心工作 | 交付成果 |
| :--- | :--- |
| 数据准备 | 样本清单、预处理与标签映射 |
| 模型评测 | 四模态候选模型对比、分类指标与工程指标分析 |
| 优化研究 | 微调、姿态结构与输入方案对比 |
| 模型选型 | 正式主选与工程备选、适用边界 |
| 工程交接 | 模型清单、配置、标签、参考代码及校验工具 |
| 研究文档 | V4 选型报告、实验记录与图表 |

## 模型选型

| 模态 | 正式主选 | 代表性评测场景 | 状态 |
| :--- | :--- | :--- | :--- |
| Text | `Johnson8187/Chinese-Emotion` | EmotionTalk、Johnson Dialogue | 已完成 |
| Audio | `iic/emotion2vec_plus_large` | CSEMOTIONS、EmotionTalk | 已完成 |
| Face | `mo-thecreator/vit-Facial-Expression-Recognition` | FER2013 标准七分类 | 已完成 |
| Pose | AGCN | IEMOCAP Session 5，五随机种子 | 已完成 |

面部模态保留 FER ResNet18 ONNX 和 HSEmotion B0 作为对话视频场景的工程候选。标准表情数据集与实际问诊场景存在域差异，标准基准主选不自动等同于最终整机部署模型。

### 代表性评测结果

| 评测协议 | Accuracy | Macro-F1 |
| :--- | ---: | ---: |
| Text · EmotionTalk | 57.66% | 48.99% |
| Text · Johnson Dialogue（来源相近） | 96.28% | 95.95% |
| Audio · CSEMOTIONS | 67.04% | 66.98% |
| Audio · EmotionTalk（有效预测） | 63.46% | 55.89% |
| Face · FER2013 | 91.28% | 91.20% |
| Pose · IEMOCAP Session 5（五次均值） | 45.18% | 37.37% |

数据来自[正式交付模型清单](deliverables/jetson_four_modal_v1_20261003/model_manifest.json)。各模态数据集和标签协议不同，不宜直接横向比较；语音有效预测指标需结合覆盖率解释，姿态以五次均值作为正式证据。结果不代表临床诊断准确率或 Jetson 实测性能。

![V4 评测流程](docs/v4/charts/v4_advisor_evaluation_workflow.png)

## 技术架构

```mermaid
flowchart TD
    A["公开数据集"] --> B["预处理与标签映射"]
    B --> T["Text / Transformers"]
    B --> U["Audio / emotion2vec+"]
    B --> F["Face / ViT 与工程候选"]
    B --> P["Pose / AGCN"]
    T --> E["模态内统一评测"]
    U --> E
    F --> E
    P --> E
    E --> S["模型对比、适配分析与选型"]
    S --> R["V4 评测报告"]
    S --> D["模型资产与参考代码"]
    D --> J["下游 Jetson 系统集成"]
```

技术栈：Python、PyTorch、Transformers、FunASR、ModelScope、OpenCV、ONNX Runtime；评测指标包含 Accuracy、Macro-F1、UAR、推理时延、RTF 与输出覆盖率。

## 项目结构

```text
depression-multimodal/
├── src/                 # 四模态源码及评测模块
├── scripts/
│   ├── data/            # 数据准备
│   ├── benchmark/       # 基准测试与优化实验
│   ├── export/          # 模型导出工具
│   ├── report/          # 报告与图表
│   └── utils/           # 辅助工具
├── experiments/         # 实验结果与证据
├── docs/                # 研究文档及 V4 正式报告
└── deliverables/
    └── jetson_four_modal_v1_20261003/
```

## 工程交付

交付版本：[jetson_four_modal_v1_20261003](deliverables/jetson_four_modal_v1_20261003/README.md)。

完整模型资产到位后，可执行交付包完整性校验：

```bash
cd deliverables/jetson_four_modal_v1_20261003
python verify_bundle.py
```

交付包包含模型资产清单、标签协议、参考实现、运行依赖及 SHA-256 校验信息。本版本记录的是原始资产封装状态；除已有 ONNX 候选外，后续 ONNX 导出、TensorRT engine 构建、量化和目标 JetPack 验证需在匹配环境中完成。本仓库并非完整整机应用。

## 复现与文档

```bash
git clone https://github.com/Manggo3/depression-multimodal.git
cd depression-multimodal
```

各模态依赖及输入协议不同，请按以下文档分别配置 Python 环境、获取授权数据及模型资产。大型权重和原始数据可能不包含于仓库中，不能保证仅克隆即可复现。

| 文档 | 用途 |
| :--- | :--- |
| [V4 正式测试报告](docs/v4/多模态情绪识别模型测试报告_V4_导师版.md) | 模型评测与选型 |
| [V4 选型与优化报告](docs/v4/多模态情绪识别模型测试选型与优化升级报告_V4.md) | 详细证据 |
| [数据准备](docs/数据准备.md) | 数据集与预处理 |
| [标签映射](docs/标签对应关系表.md) | 标签统一 |
| [实验规范](docs/实验规范.md) | 实验记录与复现 |
| [运行依赖](deliverables/jetson_four_modal_v1_20261003/RUNTIME_DEPENDENCIES.md) | Jetson 兼容性参考 |

## 使用边界

本项目用于科研与情绪识别辅助研究，不构成抑郁症临床诊断或治疗建议。使用数据和第三方模型须遵守原始许可与隐私要求。

---

<div align="center">

**Multimodal Emotion Recognition · Benchmark · Model Delivery**

</div>
