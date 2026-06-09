# 实验规范

## 目录命名

每次实验独立目录，按以下结构组织：

```
experiments/{modality}/{experiment_name}/
├── best_model.pt          # 最优模型权重
├── history.csv            # 训练历史（epoch, loss, acc, f1, uar）
├── eval/                  # 评估结果
│   ├── metrics.csv        # 主指标（ACC, F1, UAR）
│   ├── confusion_matrix.csv
│   ├── confusion_matrix_norm.csv
│   ├── per_class_metrics.csv
│   └── predictions.csv    # 逐样本预测
└── config.json            # 实验配置（超参数、数据集、种子等）
```

## 主指标

| 指标 | 说明 | 适用模态 |
|---|---|---|
| **ACC** | 准确率 | all |
| **Macro-F1** | 宏平均 F1（各类别一视同仁） | all |
| **UAR** | Unweighted Average Recall | all |
| **Weighted-F1** | 加权 F1（按样本数加权） | text |
| **RTF** | Real-Time Factor（<1 表示快于实时） | audio |
| **人脸检测覆盖率** | 检测到人脸的帧占比 | face |
| **单条推理时延** | 单样本推理耗时（s/条） | all |
| **模型显存占用** | GPU 显存占用（MB） | all |

## 随机种子规范

- 默认种子：`42`
- 多种子验证（pose 模态）：`42, 52, 62, 72, 82`
- 所有实验必须设置：
  - `torch.manual_seed(seed)`
  - `torch.cuda.manual_seed_all(seed)`
  - `numpy.random.seed(seed)`
  - `random.seed(seed)`
  - `torch.backends.cudnn.deterministic = True`
  - `torch.backends.cudnn.benchmark = False`

## 重复实验规范（repeated-seed 协议）

pose 模态因样本量小、结果对 seed 敏感，采用 repeated-seed 协议：

1. 至少跑 **5 个不同种子**
2. 报告 **均值 ± 标准差**
3. 主表以 **均值** 排名，**标准差** 作为稳定性参考
4. 单次最优结果不能直接作为最终选型依据

## 标签统一方案

| 模态 | 主表标签空间 | 说明 |
|---|---|---|
| text | positive / neutral / negative | 3 类情感极性 |
| audio | happy / neutral / sad / angry | 4 类情绪 |
| face（主表） | angry / disgust / fear / happy / sad / surprised / neutral | 7 类表情 |
| face（跨模态） | angry / happy / neutral / sad | 4 类（与 audio 对齐） |
| pose | ang / sad / neu / hap | 4 类情绪 |

## 数据集划分

| 数据集 | Split 策略 | 说明 |
|---|---|---|
| EmotionTalk | train/val/test（官方划分） | 文本、音频、视频共用 |
| CSEMOTIONS | train/val/test（随机划分） | 仅音频 |
| IEMOCAP Session5 | 按 dialog group 划分 | 仅骨骼 |
| Kinematic Actors | 按 actor group 划分 | 仅骨骼 |
| FER2013 | 官方 train/test | 仅面部 |
