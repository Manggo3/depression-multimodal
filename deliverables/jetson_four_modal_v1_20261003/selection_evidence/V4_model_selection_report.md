# 抑郁症问诊辅助系统四模态情绪识别模型测试、选型与优化升级报告（V4）

**项目名称**：抑郁症项目——多模态情绪识别 Benchmark 选型  
**报告版本**：V4.0  
**报告日期**：2026年9月3日  
**覆盖模态**：语音（Audio）、文本（Text）、姿态（Pose）、面部表情（Face）  
**报告用途**：导师汇报、模型选型、优化决策与后续系统集成  

---PAGEBREAK---

## 摘要

本报告基于仓库内现有脚本、数据清单、CSV/JSON 实验产物和历次报告，对四模态情绪识别模型进行统一复核。V4 不再把不同数据集、不同标签空间、单次最好结果和重复实验均值混为一体，而是将证据划分为“主选型证据、优化实验、探索性结果”三个等级，并对旧版表情指标中的 `anger/angry` 标签聚合错误进行了重新计算。

复核后的结论是：文本模态继续推荐 `Johnson8187/Chinese-Emotion`，但其在 Johnson Dialogue 上的高分属于同源对话数据结果，仍需外部盲测确认泛化能力；语音模态继续推荐 `emotion2vec_plus_large`，其双数据集平均表现最稳定，现有微调虽然显著提高 EmotionTalk 域内结果，但造成 CSEMOTIONS 退化；面部模态必须采用双口径选型，标准表情基准推荐 `mo_thecreator_vit`，修正后 FER2013 Accuracy 为 91.28%、Macro-F1 为 91.20%，实际对话场景则推荐 `HSEmotion B0` 作为当前免微调基线；姿态模态在 IEMOCAP Session5 主 Benchmark 中保留 `AGCN`，但其五次运行均值 Accuracy 只有 45.18%，后续迁移优化优先使用更稳定的 `CTR-GCN`。

截至本次复核，Text 已达到高分模型选型目标；Face 在标准基准上表现较高但未达到经复核后的 95%；Audio 尚未达到 80%；Pose 仍受任务与训练数据分布不匹配限制。因此，系统集成阶段应以 Text 和 Audio 为核心信号，以 Face 和 Pose 为辅助信号，不应把任何单模态输出直接解释为抑郁症诊断结论。

**关键词**：多模态情绪识别；模型测试；模型选型；分类指标；迁移学习；抑郁症问诊辅助

## 1. 导师要求与V4响应

导师意见可归纳为四项：一是形成完整的语音、文本、姿态、表情模型测试报告；二是明确每个模态最终选择的模型及选择理由；三是提供与同类模型对比的 Accuracy、Macro-F1、UAR 和分类别指标；四是说明优化升级是否真正有效，以及 Face 接近 95%、Audio 达到 80%+、Pose 训练数据适配性等目标是否已经实现。

| 导师要求 | V4处理方式 | 当前结论 |
|---|---|---|
| 四模态完整测试 | 四个模态分别给出数据、候选模型、总体指标、分类别结果和局限 | 已覆盖 |
| 明确最终选型 | 区分主 Benchmark 模型、实际对话模型和迁移升级模型 | 已给出分场景选型 |
| 同类模型指标表 | 同协议内比较 Accuracy、Macro-F1、UAR、覆盖率或标准差 | 已覆盖，不跨协议强排 |
| Face 接近95% | 重新核对 `anger/angry` 后修正旧指标 | 修正后 Accuracy=91.28%，未达到95% |
| Audio 80%+ | 同时报告免微调与全量微调结果 | 当前最高域内 Accuracy=72.50%，未达到80% |
| Pose 数据是否匹配 | 报告重复实验、部位消融、外部迁移和传统特征实验 | 已确认任务/数据分布不匹配是主要瓶颈 |

来源：`docs/导师意见响应_模态达标与适配性审查.md`；`docs/微调实施方案.md`；V4 对仓库原始结果的复核。

## 2. 评测原则、证据等级与指标

### 2.1 V4统一原则

1. 只在相同数据集、相同标签空间、相同样本口径下进行模型横向比较。
2. 多次随机种子均值优先于单次最好结果；单次最好结果只用于说明上限，不作为最终主结论。
3. 模型产生非目标标签或无效输出时，必须同时报告有效预测覆盖率，不能只对成功样本计算指标后省略分母。
4. 标准表情图片、中文对话视频、中文对话文本、语音和骨骼序列属于不同任务，不进行无条件跨模态排名。
5. 优化实验只有在独立测试集、固定切分和可追溯输出齐备时，才可升级为主选型证据。

### 2.2 证据等级

| 等级 | 定义 | V4中的用途 |
|---|---|---|
| A：主选型证据 | 有明确测试/评测清单和总体指标；重复实验时有均值与标准差 | 决定当前主推荐模型 |
| B：优化证据 | 有完整训练与评估输出，但尚缺多随机种子或跨域稳定性验证 | 判断优化方向是否有效 |
| C：探索性证据 | Smoke test、单次试验、不同类别数或不同数据集结果 | 形成后续方案，不进入主排名 |
| R：拒绝旧结论 | 原始汇总存在标签、分母或协议错误 | 不进入V4最终结论 |

### 2.3 指标说明

| 指标 | 含义 | V4使用原则 |
|---|---|---|
| Accuracy | 正确预测数占评测样本数比例 | 类别不平衡时不能单独使用 |
| Macro-F1 | 各类别F1的算术平均 | 主要选型指标之一 |
| UAR | 各类别Recall的算术平均 | 衡量类别召回均衡性 |
| Precision/Recall/F1 | 单个类别的精确率、召回率和调和平均 | 用于识别强项与薄弱类别 |
| Coverage | 有效预测数/总样本数 | 防止“丢弃无效预测后指标虚高” |
| Mean ± Std | 多随机种子均值与标准差 | 姿态模型稳定性的主报告口径 |

## 3. 数据集、任务与可比边界

| 模态 | 数据集/评测集 | 标签空间 | 样本口径 | 主要用途 |
|---|---|---|---|---|
| Text | EmotionTalk test | negative/neutral/positive | 1488 | 目标中文对话主测试 |
| Text | Johnson Dialogue | negative/neutral/positive | 2714 | 同源对话补充测试 |
| Text | TIX007 | 以二分类极性为主 | 1667 | 通用短文本压力测试，非主结论 |
| Audio | EmotionTalk audio | angry/happy/neutral/sad | 1560总样本 | 目标对话语音测试 |
| Audio | CSEMOTIONS | angry/happy/neutral/sad | 361 | 中文情绪语音跨数据集测试 |
| Face | EmotionTalk 1f/帧级 | angry/happy/neutral/sad | 口径随管线变化 | 真实对话场景测试 |
| Face | FER2013 | 7类表情 | 3589 | 标准表情基准 |
| Pose | IEMOCAP Session5 | ang/hap/neu/sad | 224评测样本 | 四分类主Benchmark |
| Pose | EmotionTalk pose | negative/neutral/positive | 1429测试样本 | 传统特征探索，不与四分类直接比较 |

来源：`datasets/**/manifests/`；`docs/数据准备.md`；各实验结果文件中的 `num_samples`、`support` 和 `eval_num_samples` 字段。

![四模态主选模型在各自主协议下的指标](charts/v4_primary_metrics.png)

图1说明：各模态采用的数据集和标签空间不同，本图仅展示各自主协议下的量级，不构成跨模态公平排名。

## 4. Text模态模型测试与选型

### 4.1 候选模型

Text 共比较7个中文模型：`Chinese-Emotion`、`Erlangshen-110M`、`Erlangshen-330M`、`WJL110 Emotion`、`UER JD Binary`、`UER Dianping` 和 `UER JD Full`。模型标签被统一映射为 negative、neutral、positive；V4 主表采用不丢弃模型输出的分类别复核结果。

### 4.2 EmotionTalk同协议对比

| 模型 | Accuracy | Macro-F1 | UAR | 结论 |
|---|---:|---:|---:|---|
| Chinese-Emotion | **0.5766** | **0.4899** | 0.4883 | 目标对话集总体最佳 |
| Erlangshen-110M | 0.3179 | 0.2819 | 0.4912 | 轻量但无法输出稳定neutral |
| Erlangshen-330M | 0.3159 | 0.2832 | **0.4995** | 容量增加未改善Accuracy |
| WJL110 Emotion | 0.3179 | 0.2453 | 0.4038 | 明显偏向negative |
| UER JD Binary | 0.2574 | 0.2435 | 0.4480 | 二分类来源与三分类任务不完全匹配 |
| UER Dianping | 0.2964 | 0.2508 | 0.4219 | 评论情感到对话情绪迁移有限 |
| UER JD Full | 0.3065 | 0.3086 | 0.4540 | Macro-F1次优但Accuracy较低 |

来源：`experiments/per_class/text_full_v2/*_emotiontalk_3class_per_class.json`；汇总见 `docs/评测完成报告.md`。

### 4.3 Johnson Dialogue同协议对比

| 模型 | Accuracy | Macro-F1 | UAR | 与Chinese-Emotion差距（ACC） |
|---|---:|---:|---:|---:|
| Chinese-Emotion | **0.9628** | **0.9595** | **0.9632** | 0.0000 |
| Erlangshen-110M | 0.6345 | 0.4722 | 0.5923 | -0.3283 |
| Erlangshen-330M | 0.6452 | 0.4762 | 0.5909 | -0.3176 |
| WJL110 Emotion | 0.6415 | 0.4551 | 0.5210 | -0.3213 |
| UER JD Binary | 0.5940 | 0.4437 | 0.5592 | -0.3688 |
| UER Dianping | 0.6415 | 0.4814 | 0.5934 | -0.3213 |
| UER JD Full | 0.6057 | 0.5259 | 0.5932 | -0.3571 |

来源：`experiments/per_class/text_johnson/*_johnson_dialogue_3class_eval_per_class.json`。

### 4.4 Chinese-Emotion分类别结果

| 数据集 | 类别 | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| EmotionTalk | negative | 0.5057 | 0.2966 | 0.3739 | 445 |
| EmotionTalk | neutral | 0.6232 | 0.7576 | 0.6839 | 858 |
| EmotionTalk | positive | 0.4130 | 0.4108 | 0.4119 | 185 |
| Johnson Dialogue | negative | 0.9870 | 0.9626 | 0.9746 | 1417 |
| Johnson Dialogue | neutral | 0.9109 | 0.9574 | 0.9336 | 705 |
| Johnson Dialogue | positive | 0.9712 | 0.9696 | 0.9704 | 592 |

来源：`experiments/per_class/text_full_v2/chinese_emotion_emotiontalk_3class_per_class.json`；`experiments/per_class/text_johnson/chinese_emotion_johnson_dialogue_3class_eval_per_class.json`。

### 4.5 TIX007补充压力测试

| 模型 | Accuracy | Macro-F1 |
|---|---:|---:|
| Erlangshen-330M | **0.8620** | **0.8612** |
| UER Dianping | 0.8110 | 0.8098 |
| Erlangshen-110M | 0.7888 | 0.7888 |
| WJL110 Emotion | 0.7684 | 0.7328 |
| Chinese-Emotion | 0.7234 | 0.5366 |
| UER JD Binary | 0.6839 | 0.6826 |
| UER JD Full | 0.6089 | 0.4149 |

该表说明“通用短文本情感”与“对话情绪”并非同一任务，TIX007 排名不能推翻面向问诊对话的主选型。另需注意，当前多数据集脚本对 Chinese-Emotion 的部分原生标签采用 `drop` 策略，TIX007 数值仅列为补充证据，不能与不丢弃输出的分类别复核结果直接合并。

来源：`experiments/text/tix_chinese_sentiment_benchmark_test/text_benchmark_summary.csv`；标签处理见 `scripts/benchmark/benchmark_text_model.py`。

### 4.6 Text选型结论

**主推荐：`Johnson8187/Chinese-Emotion`。** 它在两套对话文本数据上均优于其余候选，且能输出更丰富的原生情绪标签。**轻量备选：`Erlangshen-110M`。** 其参数内存约390 MB、EmotionTalk 推理约24.94条/秒，而 Chinese-Emotion 参数内存约2136 MB、约7.56条/秒。

边界条件：Chinese-Emotion 与 Johnson Dialogue 的发布来源高度接近，96.28%不能直接等价为跨域泛化能力。正式上线前应增加与模型训练来源无关的盲测集，并保留 EmotionTalk 上只有57.66% Accuracy、48.99% Macro-F1这一现实结果。

## 5. Audio模态模型测试与选型

### 5.1 EmotionTalk免微调对比

| 模型 | Accuracy | Macro-F1 | UAR | Coverage | 关键问题 |
|---|---:|---:|---:|---:|---|
| emotion2vec+ Base | 0.6655 | 0.5564 | 0.5893 | 1390/1560 | 170条输出不在目标标签内 |
| emotion2vec+ Large | 0.6346 | **0.5589** | **0.6200** | 1445/1560 | 115条输出不在目标标签内 |
| SenseVoice Small | **0.7239** | 0.5225 | 0.4625 | 1398/1560 | neutral偏向明显 |
| Wav2Vec2-SUPERB-ER | 0.2994 | 0.2633 | 0.3670 | **1560/1560** | angry召回高但精确率低 |

表中 Accuracy、Macro-F1 和 UAR 沿用原结果对有效预测的统计口径，因此必须与 Coverage 一起解释。SenseVoice 的 Accuracy 最高，但Macro-F1和UAR较低；emotion2vec+ Large在类别均衡性和跨数据集稳定性上更好。

来源：`experiments/audio/multidataset/multidataset_audio_benchmark_summary.csv`；`docs/评测完成报告.md`。

### 5.2 CSEMOTIONS免微调对比

| 模型 | Accuracy | Macro-F1 | UAR | Coverage |
|---|---:|---:|---:|---:|
| emotion2vec+ Large | **0.6704** | **0.6698** | **0.6902** | 361/361 |
| emotion2vec+ Base | 0.6260 | 0.6260 | 0.6452 | 361/361 |
| SenseVoice Small | 0.5070 | 0.5067 | 0.5231 | 359/361 |
| Wav2Vec2-SUPERB-ER | 0.4848 | 0.4553 | 0.4616 | 361/361 |

来源：`experiments/audio/multidataset/multidataset_audio_benchmark_summary.csv`；`docs/评测完成报告.md`。

### 5.3 emotion2vec+ Large分类别结果

| 数据集 | 类别 | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| EmotionTalk有效预测 | angry | 0.6744 | 0.6133 | 0.6424 | 331 |
| EmotionTalk有效预测 | happy | 0.3077 | 0.6000 | 0.4068 | 160 |
| EmotionTalk有效预测 | neutral | 0.8289 | 0.6512 | 0.7294 | 863 |
| EmotionTalk有效预测 | sad | 0.3636 | 0.6154 | 0.4571 | 91 |
| CSEMOTIONS | angry | 0.9697 | 0.5565 | 0.7072 | 115 |
| CSEMOTIONS | happy | 0.6146 | 0.6556 | 0.6344 | 90 |
| CSEMOTIONS | neutral | 0.5103 | 1.0000 | 0.6758 | 74 |
| CSEMOTIONS | sad | 0.8333 | 0.5488 | 0.6618 | 82 |

来源：`docs/评测完成报告.md`第2章；有效输出数来自 `experiments/audio/multidataset/multidataset_audio_benchmark_summary.csv`。

### 5.4 全量微调效果

![语音微调呈现域内提升与跨数据集退化](charts/v4_audio_finetune_tradeoff.png)

以 `Wav2Vec2-SUPERB-ER` 为基座，在 EmotionTalk train/val 上完成监督微调后得到：

| 评测集 | 状态 | Accuracy | Macro-F1 | UAR | 相对免微调结论 |
|---|---|---:|---:|---:|---|
| EmotionTalk | 免微调 | 0.2994 | 0.2633 | 0.3670 | 基线 |
| EmotionTalk | 微调后 | **0.7250** | **0.6003** | **0.6113** | ACC +0.4256，F1 +0.3370 |
| CSEMOTIONS | 免微调 | **0.4848** | **0.4553** | **0.4616** | 跨域基线 |
| CSEMOTIONS | 微调后 | 0.4266 | 0.3375 | 0.3725 | ACC -0.0582，F1 -0.1178 |

来源：`experiments/audio_finetune/emotiontalk_superb_cuda_full/eval_emotiontalk/metrics.csv`；`experiments/audio_finetune/emotiontalk_superb_cuda_full/eval_csemotions/metrics.csv`。

优化结论：监督微调确实学到了目标域特征，但当前方案属于明显的域内优化，不能证明跨数据集泛化提升。Audio 仍未达到导师提出的80% Accuracy；当前主推荐继续使用 `emotion2vec_plus_large`，下一轮优化应改为以它为基座、加入目标对话数据和跨域约束，并用至少3个随机种子复核。

## 6. Face模态模型测试与选型

### 6.1 FER2013标准基准对比

旧版报告把 `mo_thecreator_vit` 的 `anger` 预测别名修正成 `angry` 时，汇总分母和真假阳性计数处理不一致：旧汇总写 `total_samples=2329`，但七类support之和为3589。V4 从原始混淆矩阵重新将预测标签 `anger` 归一为 `angry`，再计算七分类指标。

| 模型 | Accuracy | Macro-F1 | UAR | 证据状态 |
|---|---:|---:|---:|---|
| mo_thecreator_vit（V4重算） | **0.9128** | **0.9120** | **0.9066** | A：接受 |
| abhilash88 | 0.6868 | 0.6637 | 0.6499 | A：接受 |
| trpakov_vit | 0.6483 | 0.6303 | 0.6261 | A：3574/3589有效样本 |
| onnx_fer_resnet18 | 0.6422 | 0.6264 | 0.6080 | A：接受 |
| mo_thecreator_vit（旧汇总） | 0.9373 | 0.9379 | 0.9268 | R：分母/别名聚合不一致，不再采用 |

来源：原始混淆矩阵 `experiments/per_class/face_fer2013/mo_thecreator_vit_fer2013_per_class.json`；V4复核结果 `experiments/report_v4/face_fer2013_label_normalization_audit.json`。

### 6.2 mo_thecreator_vit修正后的分类别指标

| 类别 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| angry | 0.9037 | 0.8844 | 0.8939 | 467 |
| disgust | 0.9804 | 0.8929 | 0.9346 | 56 |
| fear | 0.8382 | 0.8770 | 0.8571 | 496 |
| happy | 0.9749 | 0.9553 | 0.9650 | 895 |
| neutral | 0.8793 | 0.9242 | 0.9012 | 607 |
| sad | 0.8944 | 0.8821 | 0.8882 | 653 |
| surprise | 0.9578 | 0.9301 | 0.9438 | 415 |

修正后模型仍是FER2013候选中的最优模型，但91.28%不能表述为已经达到95%。

### 6.3 EmotionTalk实际对话场景

同一仓库存在不同Face评测管线，V4分别列出，不合并排名。

**管线A：1帧/utterance工程管线**

| 模型 | 4类Accuracy | 4类Macro-F1 | FPS | 工程结论 |
|---|---:|---:|---:|---|
| onnx_fer_resnet18 | **0.5162** | 0.3733 | **22.9** | Accuracy和速度更高 |
| HSEmotion B0 | 0.4234 | **0.3797** | 12.0 | 类别均衡性略优，作为对话基线 |
| HSEmotion B2 | 0.4179 | 0.3748 | 9.3 | 未超过B0 |

来源：`experiments/face/emotiontalk_1f/face_benchmark_final.csv`。

**管线B：统一分类别复核**

| 模型 | Accuracy | Macro-F1 | UAR | 有效样本/口径 |
|---|---:|---:|---:|---|
| trpakov_vit | **0.5500** | 0.2196 | 0.2387 | 1560 |
| abhilash88 | 0.3888 | 0.1849 | 0.2102 | 1129有效样本 |
| onnx_fer_resnet18 | 0.3747 | **0.3064** | 未记录 | 1929帧输入，含未检出人脸 |
| mo_thecreator_vit | 0.0513 | 0.0589 | 0.0846 | 1560 |

来源：`experiments/per_class/face_full_v7/face_per_class_summary_emotiontalk_4class.json`；`docs/评测完成报告.md`。

结果说明，标准表情基准与真实对话视频存在明显domain gap。`mo_thecreator_vit`不能作为不经适配的对话场景直接部署模型。

### 6.4 Face全量微调结果

| 评测集 | 标签口径 | 样本数 | Accuracy | Macro-F1 | UAR |
|---|---|---:|---:|---:|---:|
| EmotionTalk | 4类帧级 | 5250 | **0.5387** | **0.4618** | 0.4834 |
| FER2013 | 4类子集 | 2622 | 0.5725 | 0.5291 | **0.5638** |

来源：`experiments/face_finetune/emotiontalk_mothecreator_cuda_full/eval_emotiontalk/metrics.csv`；`experiments/face_finetune/emotiontalk_mothecreator_cuda_full/eval_fer2013/metrics.csv`。

该结果是B级优化证据。它表明对话域训练可以得到可用提升，但由于微调评测是4类、标准基准主表是7类，且样本口径不同，不能直接用“0.4618减0.0589”宣称严格提升幅度；同时FER2013四类结果并未保持原标准基准优势，提示存在域适配与遗忘问题。

### 6.5 Face选型结论

**标准表情主推荐：`mo_thecreator_vit`，V4修正后 ACC=91.28%、Macro-F1=91.20%。**  
**实际对话免微调基线：`HSEmotion B0`；若追求速度和Accuracy，可保留 `onnx_fer_resnet18`。**  
**升级路线：标准表情预训练 + EmotionTalk二阶段微调 + 双域联合验证。**

## 7. Pose模态模型测试与选型

### 7.1 IEMOCAP Session5主Benchmark

| 模型 | 运行口径 | Accuracy | Macro-F1 | UAR | 解释 |
|---|---|---:|---:|---:|---|
| BiLSTM | 单次基线 | 0.2321 | 0.2351 | 0.4382 | 基线 |
| ST-GCN | 单次基线 | 0.2768 | 0.2499 | 0.3840 | 图卷积基线 |
| AGCN | 5-seed mean ± std | 0.4518 ± 0.0997 | **0.3737 ± 0.0764** | **0.4701 ± 0.0483** | 综合F1/UAR最优 |
| CTR-GCN | 5-seed mean ± std | **0.4554 ± 0.1350** | 0.3559 ± 0.1172 | 0.4579 ± 0.1371 | Accuracy略高但方差更大 |

来源：`experiments/pose/ablation/session5_repeated_seed_pilot/session5_repeated_seed_mean_std.csv`；单次基线见 `experiments/pose/pose_backbone_comparison_current.csv`。

![IEMOCAP Session5姿态模型重复实验稳定性](charts/v4_pose_repeated_seed.png)

AGCN 某一随机种子曾达到 ACC=0.6071、Macro-F1=0.4735、UAR=0.5112，但该值只是5次运行中的单次最好结果。V4不再把60.71%作为最终姿态结论，主结论固定为五次运行均值45.18%。

### 7.2 身体部位消融

| 骨架子集 | 运行数 | Accuracy mean | Macro-F1 mean | UAR mean |
|---|---:|---:|---:|---:|
| Torso + arms | 5 | 0.3308 | **0.2798** | **0.3752** |
| Upper body no hands | 5 | **0.3361** | 0.2695 | 0.3700 |
| Upper body | 5 | 0.2598 | 0.2014 | 0.3702 |
| No head | 5 | 0.2261 | 0.1767 | 0.3221 |
| Full shared21 | 5 | 0.2770 | 0.1852 | 0.3065 |

来源：`experiments/pose/ablation/bodypart_ablation_repeated_seed/session5_bodypart_repeated_seed_mean_std.csv`。

消融结果说明，对话姿态的有效信号主要来自躯干和手臂；盲目增加全身关节点反而降低Macro-F1和UAR。

### 7.3 Kinematic到Session5迁移

| Backbone | 选择best的指标 | Scratch F1 | Warm F1 | ΔF1 | ΔACC | ΔUAR |
|---|---|---:|---:|---:|---:|---:|
| CTR-GCN | val_uar | 0.1553 | 0.1848 | +0.0295 | +0.0623 | +0.0273 |
| CTR-GCN | val_macro_f1 | 0.1805 | 0.2370 | **+0.0565** | +0.0421 | +0.0098 |
| AGCN | val_uar | 0.2116 | 0.1828 | -0.0288 | -0.0457 | +0.0491 |
| AGCN | val_macro_f1 | 0.2116 | 0.2292 | +0.0175 | +0.0912 | +0.0014 |

来源：`experiments/pose/transfer/kinematic_real_ctrgcn_repeated/ctrgcn_transfer_repeated_seed_mean_std.csv`；`experiments/pose/transfer/kinematic_real_agcn_repeated/agcn_transfer_repeated_seed_mean_std.csv`。

CTR-GCN 的迁移增益方向更一致，因此“当前Benchmark选AGCN”和“下一步迁移选CTR-GCN”并不矛盾。

### 7.4 传统特征三分类探索

| 模型 | Test Accuracy | Test Macro-F1 | Test UAR | 主要现象 |
|---|---:|---:|---:|---|
| Random Forest | 0.5710 | 0.3350 | 0.3598 | neutral召回0.8704，positive召回0.0184 |
| Extra Trees | **0.5731** | 0.3260 | 0.3565 | neutral偏向最严重 |
| SVM-RBF | 0.5059 | **0.4302** | **0.4426** | 三类召回更均衡 |

来源：`experiments/pose/classic*/metrics.json`（3个传统特征实验目录）。

该实验使用EmotionTalk三分类、1429条测试样本，不能与IEMOCAP四分类主Benchmark直接排名。SVM-RBF说明手工上半身运动特征具有可用价值，可作为轻量对照或与GCN融合，但当前仍属于C级探索性证据。

### 7.5 Pose选型结论

**主Benchmark推荐：`AGCN`，采用5-seed均值 ACC=45.18%、Macro-F1=37.37%、UAR=47.01%。**  
**迁移升级推荐：`CTR-GCN + 更贴近对话情绪姿态的数据预训练`。**  
**轻量探索：`SVM-RBF` 上半身传统特征。**

## 8. 四模态最终选型与系统定位

| 模态 | 当前主选 | 适用场景 | 主证据 | 系统定位 |
|---|---|---|---|---|
| Text | Chinese-Emotion | 中文问诊/对话文本 | EmotionTalk与Johnson三分类 | 核心判别信号 |
| Audio | emotion2vec+ Large | 中文对话语音 | 两数据集四分类横评 | 核心补充信号 |
| Face | mo_thecreator_vit | FER2013标准表情 | V4修正七分类指标 | 标准场景能力上限 |
| Face | HSEmotion B0 | EmotionTalk对话视频 | 1f工程管线 | 实际对话辅助基线 |
| Pose | AGCN | IEMOCAP四分类Benchmark | 5-seed均值 | 辅助信号 |
| Pose | CTR-GCN | 后续外部数据迁移 | Kinematic迁移3-seed | 优化主线 |

不能把表中各模态最高准确率直接排成统一名次，因为数据集难度、标签数、样本分布和评测协议不同。系统融合时建议采用“Text主导、Audio增强、Face/Pose低权重辅助”的策略，并使用验证集校准置信度，而不是手工按单个Accuracy直接设权重。

## 9. 优化升级总体结论

### 9.1 已验证有效的升级

1. Audio监督微调显著提高EmotionTalk域内表现，证明目标域标注具有价值。
2. Pose的Kinematic warm-start在CTR-GCN上出现可重复增益，证明更匹配的源数据优于继续盲换backbone。
3. Pose身体部位消融确认Torso + arms优于Full shared21，后续应优先上半身建模。
4. SVM-RBF传统特征结果表明，姿态轻量模型可以改善类别均衡性，适合作为融合对照。
5. V4统一了Face标签别名，避免错误的95%达标结论进入导师汇报。

### 9.2 尚未达标或不能下结论的部分

1. Audio当前最高域内Accuracy为72.50%，未达到80%；跨数据集还出现退化。
2. Face修正后的FER2013 Accuracy为91.28%，未达到95%；对话场景更低。
3. Face微调前后使用的类别数和样本口径不同，不能直接宣称严格提升幅度。
4. Pose的45.18%是当前更可信均值；60.71%只是单次最好结果。
5. Text在同源Johnson数据上的96.28%需要外部盲测，不能直接代表真实问诊泛化。

### 9.3 下一阶段优先级

| 优先级 | 工作 | 完成门槛 |
|---:|---|---|
| P0 | 修复统一评测器：先归一标签，再计算指标；禁止静默drop | 每个模型报告总样本、有效数、无效数、混淆矩阵 |
| P0 | 固化数据切分和manifest | train/val/test互斥，输出split manifest和随机种子 |
| P1 | Audio以emotion2vec为基座做目标域微调 | 至少3 seeds，同时报告EmotionTalk和CSEMOTIONS |
| P1 | Face做FER2013→EmotionTalk两阶段微调 | 同时保持标准域和对话域验证，统一4类对照 |
| P1 | Text增加独立来源盲测集 | 不与模型发布者/训练语料同源，保留全量输出 |
| P2 | Pose推进CTR-GCN迁移和Torso+arms融合 | 固定5 seeds，与scratch同切分对照 |
| P2 | 多模态融合 | 先做验证集校准，再在冻结测试集一次评估 |

## 10. 面向导师的最终表述

建议汇报时采用以下结论：

“本项目已经完成四模态候选模型的系统性横向评测，并形成分场景选型。文本模态当前最强，但高分主要来自同源对话数据，仍需外部盲测；语音模态的最稳免微调模型是emotion2vec_plus_large，监督微调能明显改善目标域但尚未达到80%且存在跨域退化；面部模态在修正标签聚合后，标准FER2013基准为91.28%，未达到95%，真实对话视频需要单独适配；姿态模态的可信主结果是AGCN五次运行均值45.18%，其瓶颈主要来自训练任务和数据分布错位，下一阶段应优先推进CTR-GCN迁移与上半身特征融合。”

这一表述同时说明了已完成工作、当前最优模型、未达标部分、优化证据和下一步可执行路线，不使用单次最好结果或错误标签汇总掩盖问题。

## 11. 局限性与风险

1. 部分早期结果只保存了汇总文件，缺少完全一致的运行配置、环境快照或预测文件。
2. Text不同脚本对Chinese-Emotion的关切、疑问、惊奇标签分别采用“映射为neutral”或“drop”，因此V4只把不丢弃输出的分类别复核作为主结果。
3. Audio部分模型存在非目标标签输出，旧指标是有效预测条件下的结果；后续必须统一失败样本处置规则。
4. Face存在多套人脸检测、取帧和标签口径，只有同一管线内部可直接比较。
5. Pose Session5重复实验输出字段标记为 `eval_split=val`，当前更适合称为“固定评测划分”，尚不能替代严格外部测试。
6. 本报告评估的是情绪识别模型，不是抑郁症临床诊断模型；输出不得替代专业评估。

## 12. 证据索引与复现入口

| 证据ID | 主要文件 | 支撑内容 | 等级 |
|---|---|---|---|
| T1 | `experiments/per_class/text_full_v2/` | EmotionTalk文本分类别结果 | A |
| T2 | `experiments/per_class/text_johnson/` | Johnson文本分类别结果 | A |
| T3 | `experiments/text/tix_chinese_sentiment_benchmark_test/` | TIX补充压力测试 | C |
| A1 | `experiments/audio/multidataset/multidataset_audio_benchmark_summary.csv` | Audio双数据集横评、Coverage和工程指标 | A |
| A2 | `experiments/audio_finetune/emotiontalk_superb_cuda_full/` | Audio全量微调与跨域评测 | B |
| F1 | `experiments/per_class/face_fer2013/` | FER2013原始混淆与候选结果 | A/R |
| F2 | `experiments/report_v4/face_fer2013_label_normalization_audit.json` | Face标签别名重算 | A |
| F3 | `experiments/face/emotiontalk_1f/` | 对话场景工程管线 | A |
| F4 | `experiments/face_finetune/emotiontalk_mothecreator_cuda_full/` | Face全量微调输出 | B |
| P1 | `experiments/pose/ablation/session5_repeated_seed_pilot/` | AGCN/CTR-GCN五次运行均值 | A |
| P2 | `experiments/pose/ablation/bodypart_ablation_repeated_seed/` | 身体部位消融 | A |
| P3 | `experiments/pose/transfer/kinematic_real_*_repeated/` | 外部迁移重复实验 | B |
| P4 | `experiments/pose/classic*/metrics.json` | 传统特征三分类 | C |

推荐复现入口：

- Text：`scripts/benchmark/benchmark_text_model.py`、`scripts/benchmark/benchmark_text_per_class.py`
- Audio：`scripts/benchmark/benchmark_audio_model.py`、`scripts/benchmark/run_audio_finetune_experiment.py`
- Face：`scripts/benchmark/benchmark_face_model.py`、`scripts/benchmark/run_face_finetune_experiment.py`、`scripts/report/audit_face_fer2013_labels.py`
- Pose：`scripts/benchmark/run_pose_session5_repeated_seed.py`、`scripts/benchmark/run_pose_transfer_repeated_seed.py`
- 报告：`scripts/report/generate_v4_charts.py`、`scripts/report/render_markdown_to_docx.py`

## 13. V4相对旧版的主要修订

1. 将Face旧版93.73% Accuracy修正为基于3589样本原始混淆矩阵重算的91.28%。
2. 将Pose最终主结果从单次最好60.71%改为5-seed均值45.18%。
3. 新增Text多数据集协议差异和Chinese-Emotion标签drop风险说明。
4. 新增Audio全量微调的域内提升与跨域退化结论。
5. 新增Face全量微调结果并标明类别数/样本口径不可直接比较。
6. 新增7月Pose传统特征SVM、Random Forest和Extra Trees结果。
7. 增加证据等级、Coverage、可比边界、导师目标达成状态和复现索引。

---

**报告结论状态**：V4可用于当前导师汇报；其中A级结果可作为当前选型依据，B/C级结果应作为优化方向或补充实验，不应改写成已完成的最终性能承诺。
