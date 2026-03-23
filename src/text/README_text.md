# Text 模块说明

## 1. 目标
- 文本情绪分类基线与模型对比。

## 2. 关键脚本
- 推理：`src/text/text.py`
- 基准测试：`src/text/benchmark_text_model.py`

## 3. 常用命令
```bash
python src/text/text.py --realtime
python src/text/text.py --text "我今天有点焦虑"
python src/text/benchmark_text_model.py --out-dir experiments/text
```
