# 文本模态（Text）

## 1. 目标
- 在同一批中文文本上对比情感模型表现与推理速度。
- 输出模型级对比表和逐条文本预测明细，便于多模态融合。

## 2. 核心脚本
- 推理脚本（实时+本地）：`text/text.py`
- 对比评测：`text/benchmark_text_model.py`

## 3. 环境配置
推荐环境：`text_env`（Python 3.9）

```bash
conda create -n text_env python=3.9 -y
conda activate text_env
pip install torch transformers datasets sentencepiece accelerate scikit-learn pandas
```

## 4. 模型大小、分类类别与类别数
说明：体积为常见 FP32 权重量级估算；类别以模型 `config.id2label` 为准。

| 模型 | 体积（约） | 官方分类类别（常见） | 类别数 |
|---|---:|---|---:|
| `IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment` | `0.4GB ~ 0.5GB` | `negative, positive` | 2 |
| `IDEA-CCNL/Erlangshen-Roberta-330M-Sentiment` | `1.2GB ~ 1.4GB` | `negative, positive` | 2 |
| `uer/roberta-base-finetuned-jd-binary-chinese` | `0.35GB ~ 0.45GB` | `negative, positive` | 2 |
| `uer/roberta-base-finetuned-dianping-chinese` | `0.35GB ~ 0.45GB` | 常见 `negative, positive`（以 `id2label` 为准） | 常见 2 |
| `uer/roberta-base-finetuned-jd-full-chinese` | `0.35GB ~ 0.45GB` | `1, 2, 3, 4, 5`（评分等级） | 5 |

## 5. 最终选择（Text）
最终模型：`IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment`

## 6. 运行脚本（text.py）

```bash
# 实时终端输入
python text/text.py --realtime
```

```bash
# 单句文本
python text/text.py --text "我今天有点焦虑"
```

```bash
# 本地文件（txt/csv/jsonl）
python text/text.py --input-path "text/samples/test.csv" --text-col text
```

## 7. Benchmark 运行脚本

```bash
python text/benchmark_text_model.py --data text/samples/test.csv --out-dir text/output
```

```bash
python text/benchmark_text_model.py --data text/samples/test.csv --models-json "[{\"name\":\"m1\",\"model_id\":\"IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment\"}]"
```

## 8. 输出文件
- `text/output/text_benchmark_summary.csv`
- `text/output/text_benchmark_details.json`
