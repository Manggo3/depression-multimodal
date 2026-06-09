# Text 模块说明

## 目标

中文文本情绪/情感分类，为多模态系统提供文本模态情绪识别能力。

## 关键脚本

| 脚本 | 说明 |
|---|---|
| `text.py` | 单条文本推理 |
| `benchmark_text_model.py` | 多模型基准测试 |
| `train_text_classifier.py` | 微调训练 |
| `eval_text_classifier.py` | 评估 |

## 候选模型

| 模型 | 来源 | 显存 | 说明 |
|---|---|---|---|
| `Johnson8187/Chinese-Emotion` | HuggingFace | 2,136 MB | **主推荐**，对话情绪专家 |
| `IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment` | HuggingFace | 390 MB | 轻量备选 |
| `IDEA-CCNL/Erlangshen-Roberta-330M-Sentiment` | HuggingFace | 1,242 MB | 通用场景最优 |
| `uer/roberta-base-finetuned-jd-binary-chinese` | HuggingFace | 390 MB | 电商二分类 |
| `uer/roberta-base-finetuned-dianping-chinese` | HuggingFace | 390 MB | 点评二分类 |
| `uer/roberta-base-finetuned-jd-full-chinese` | HuggingFace | 390 MB | 电商五星评分 |
| `WJL110/emotion-classifier` | HuggingFace | 390 MB | 中文三分类情绪 |

## 常用命令

```bash
# 单条推理
python src/text/text.py --text "我今天很难过"

# 基准测试
python src/text/benchmark_text_model.py \
  --manifest-csv datasets/emotiontalk/manifests/text_emotiontalk_3class_test.csv \
  --out-dir experiments/text/emotiontalk_3class_benchmark_test

# 微调训练
python src/text/train_text_classifier.py \
  --manifest-csv datasets/emotiontalk/manifests/text_emotiontalk_3class_train.csv \
  --model-id IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment \
  --out-dir experiments/text/finetuned_erlangshen_110m
```

## 标签方案

主表统一为 3 类情感极性：`positive` / `neutral` / `negative`

不同模型的原生标签通过 `map_model_label()` 函数统一映射。

## 当前结果

### 三数据集汇总

| 模型 | EmotionTalk ACC | Johnson ACC | TIX ACC | EmotionTalk F1 | 显存(MB) |
|---|---|---|---|---|---|
| **Chinese-Emotion** | **0.5879** | **0.9798** | 0.7234 | **0.5375** | 2,136 |
| Erlangshen-330M | 0.3159 | 0.6452 | **0.8620** | 0.2833 | 1,242 |
| Erlangshen-110M | 0.3179 | 0.6345 | 0.7888 | 0.2819 | 390 |
| UER Dianping | 0.2964 | 0.6415 | 0.8110 | 0.2508 | 390 |

### 选型结论

| 角色 | 模型 | 理由 |
|---|---|---|
| 主推荐 | Chinese-Emotion | 对话情绪专家，EmotionTalk + Johnson 双数据集最优 |
| 轻量备选 | Erlangshen-110M | 390MB，0.04s/条，三数据集稳定 |
| 通用场景 | Erlangshen-330M | TIX007 通用情感最优 |

## 输出位置

- `experiments/text/{experiment}/`
  - `text_benchmark_summary.csv`
  - `text_benchmark_details.json`
