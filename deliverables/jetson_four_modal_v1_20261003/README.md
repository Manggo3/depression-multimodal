# 四模态模型 Jetson 移植交付包

## 1. 交付状态

本目录是从 `D:\LQ\pythonProject\抑郁症项目` 及本机模型缓存中独立汇总出的四模态模型资产包。源模型、实验结果和项目代码均未修改。

- 交付版本：`jetson_four_modal_v1_20261003`
- 当前状态：原始权重、配置、标签、参考代码和选型证据已封装
- 尚未执行：ONNX 导出、TensorRT engine 构建、FP16/INT8 量化、具体 JetPack 环境验证
- 原因：TensorRT engine 与 Jetson 型号、JetPack、CUDA、TensorRT 版本强相关，不应在硬件环境未确定时提前生成

## 2. 四模态正式主选

| 模态 | 正式主选 | 本包位置 | 选型口径 |
|---|---|---|---|
| Text | `Johnson8187/Chinese-Emotion` | `text/model/` | 中文对话文本主模型 |
| Audio | `iic/emotion2vec_plus_large` | `audio/model/` | 两套中文语音数据的跨数据集稳定性 |
| Face | `mo-thecreator/vit-Facial-Expression-Recognition` | `face/primary_standard/model/` | FER2013 标准七分类主模型 |
| Pose | `AGCN` | `pose/agcn/seeds/` | IEMOCAP Session5 五随机种子均值 |

正式指标见 `model_manifest.json` 与 `selection_evidence/V4_model_selection_report.md`。

## 3. Jetson 工程备选

Face 标准基准与真实问诊视频存在明显域差异，因此额外保留两套工程候选：

- `face/deployment_candidates/fer_resnet18.onnx`：EmotionTalk 1 帧工程管线 ACC 0.5162，约 22.9 FPS；适合优先跑通 Jetson ONNX/TensorRT 链路。
- `face/deployment_candidates/hsemotion_b0.pt`：EmotionTalk Macro-F1 0.3797，类别均衡性略优。

这两套候选不能替代 FER2013 标准基准中的正式主选，也不能与标准七分类指标直接比较。

## 4. Pose 权重说明

`pose/agcn/seeds/` 保存 seed 42、52、62、72、82 的五份 checkpoint。正式结果是五次运行均值，不存在一份“均值权重”。

- 正式五次均值：ACC 0.4518、Macro-F1 0.3737、UAR 0.4701
- seed72 单次结果：ACC 0.6071、Macro-F1 0.4735、UAR 0.5112
- 若后续必须先选一份权重做工程移植，可从 seed72 开始；但报告中仍必须把它标为单次最好结果
- checkpoint 输入：`seq_len=96`、`num_joints=21`、`in_channels=4`
- 类别顺序：`ang=0, sad=1, neu=2, hap=3`

注意：该 checkpoint 与项目实时演示程序的 23 关节、64 帧输入并不直接兼容。移植时必须复用 `pose/reference/agcn_model_and_dataset.py` 中的结构与预处理约定，或单独完成 21/23 关节适配并重新验证。

## 5. 目录结构

```text
jetson_four_modal_v1_20261003/
├── README.md
├── model_manifest.json
├── checksums.sha256
├── verify_bundle.py
├── RUNTIME_DEPENDENCIES.md
├── text/
│   ├── model/
│   ├── labels.json
│   ├── reference/
│   └── evidence/
├── audio/
│   ├── model/
│   ├── labels.json
│   ├── reference/
│   └── evidence/
├── face/
│   ├── primary_standard/model/
│   ├── deployment_candidates/
│   ├── labels.json
│   ├── reference/
│   └── evidence/
├── pose/
│   ├── agcn/seeds/
│   ├── labels.json
│   ├── reference/
│   └── evidence/
└── selection_evidence/
```

## 6. 完整性验证

在 Windows 或 Jetson Linux 上进入本目录后执行：

```bash
python verify_bundle.py
```

预期结果：所有清单文件均显示 `[OK]`，最后输出 `Verification passed`。如复制到移动硬盘或开发板后出现哈希不一致，不要继续转换模型，应先重新复制对应文件。

## 7. 后续移植顺序

1. 确认 Jetson 型号、内存、JetPack、CUDA 和 TensorRT 版本。
2. 先用 Face ONNX 候选打通摄像头、预处理、ONNX Runtime/TensorRT 和标签输出。
3. 再迁移 Pose AGCN，先固定 21 关节、96 帧输入协议。
4. Text 与 Audio 权重较大，先完成离线 PyTorch/FunASR 基线，再评估 FP16、INT8 或轻量备选。
5. 每次转换后都使用固定样本比较原模型与部署模型输出，不能只验证“程序能运行”。

## 8. 使用边界

- 本包用于情绪识别与问诊辅助研究，不构成抑郁症医学诊断模型。
- 上游模型许可文件未在原缓存中完整保存；正式发布产品前需要分别核对 Hugging Face、ModelScope 和 HSEmotion 的当前许可证及商用条件。
- `reference/` 中代码用于追溯加载、标签与预处理口径，不代表已经完成 Jetson 环境适配。
