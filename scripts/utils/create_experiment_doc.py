#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""创建规范的实验文档"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


def create_experiment_plan(
    exp_id: str,
    exp_name: str,
    output_dir: Path,
    template_path: Optional[Path] = None,
) -> Path:
    """创建实验方案文档

    Args:
        exp_id: 实验编号，如 EXP-POSE-20260701-001
        exp_name: 实验名称
        output_dir: 输出目录
        template_path: 模板路径（可选）

    Returns:
        生成的文档路径
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{exp_id}_plan.md"

    content = f"""# 实验方案

## 文档信息

| 项目 | 内容 |
|------|------|
| **方案编号** | {exp_id} |
| **方案名称** | {exp_name} |
| **创建日期** | {datetime.now().strftime('%Y-%m-%d')} |
| **负责人** | - |
| **状态** | 草稿 |

---

## 一、实验背景

### 1.1 问题描述

{{描述当前存在的问题或需要验证的假设}}

### 1.2 实验目的

{{明确实验的目标}}

### 1.3 预期成果

| 成果类型 | 具体内容 |
|----------|----------|
| 模型文件 | {{best_model.pt 路径}} |
| 评测报告 | {{report.md 路径}} |
| 结论 | {{一句话总结}} |

---

## 二、实验设计

### 2.1 数据集

| 数据集 | 版本 | 样本数 | 标签空间 | 来源 |
|--------|------|--------|----------|------|
| {{数据集名}} | {{v1.0}} | {{数量}} | {{标签列表}} | {{路径}} |

### 2.2 模型架构

| 组件 | 配置 |
|------|------|
| Backbone | {{模型名称}} |
| 输入维度 | {{C, T, V, M}} |
| 隐藏层 | {{配置}} |
| 输出维度 | {{类别数}} |
| 参数量 | {{M}} |

### 2.3 超参数

```yaml
# 训练配置
epochs: 20
batch_size: 16
learning_rate: 3e-4
optimizer: Adam
scheduler: CosineAnnealingLR

# 数据配置
seq_len: 96
target_fps: 15
num_joints: 33

# 随机种子
seed: 42
```

---

## 三、实施步骤

### 3.1 数据准备

```bash
# Step 1: {{描述}}
python {{script}} --{{param}} {{value}}
```

### 3.2 模型训练

```bash
# Step 2: 训练
python src/pose/models/train_{{backbone}}.py \\
  --manifest-csv {{path}} \\
  --out-dir {{path}} \\
  --seq-len 96 \\
  --epochs 20 \\
  --batch-size 16 \\
  --seed 42
```

### 3.3 模型评测

```bash
# Step 3: 评测
python src/pose/eval/eval_{{backbone}}.py \\
  --checkpoint {{path}} \\
  --manifest-csv {{path}} \\
  --out-dir {{path}}
```

---

## 四、评测指标

| 指标 | 计算公式 | 目标值 | 优先级 |
|------|----------|--------|--------|
| ACC | correct / total | >55% | ⭐⭐ |
| Macro-F1 | mean(F1_i) | >50% | ⭐⭐⭐ |
| UAR | mean(Recall_i) | >50% | ⭐⭐⭐ |
| Neutral Recall | TN / (TN + FP) | >60% | ⭐⭐⭐⭐⭐ |

---

## 五、风险评估

| 风险 | 可能性 | 影响 | 应对措施 |
|------|--------|------|----------|
| 过拟合 | 中 | 高 | Early stopping, dropout |
| 数据不足 | 低 | 中 | 数据增强 |

---

## 六、变更记录

| 版本 | 日期 | 变更内容 | 变更人 |
|------|------|----------|--------|
| v1.0 | {datetime.now().strftime('%Y-%m-%d')} | 初始版本 | - |
"""

    output_path.write_text(content, encoding='utf-8')
    print(f"[OK] Created experiment plan: {output_path}")
    return output_path


def create_experiment_log(
    exp_id: str,
    exp_name: str,
    output_dir: Path,
    config: Optional[Dict] = None,
) -> Path:
    """创建实验结果日志文档

    Args:
        exp_id: 实验编号
        exp_name: 实验名称
        output_dir: 输出目录
        config: 实验配置（可选）

    Returns:
        生成的文档路径
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{exp_id}_log.md"

    config_str = ""
    if config:
        config_str = "```json\n" + json.dumps(config, indent=2, ensure_ascii=False) + "\n```"
    else:
        config_str = "```json\n{\n  \"model\": \"AGCN\",\n  \"dataset\": \"EmotionTalk\",\n  \"seq_len\": 96,\n  \"epochs\": 20,\n  \"batch_size\": 16,\n  \"learning_rate\": 3e-4,\n  \"seed\": 42\n}\n```"

    content = f"""# 实验结果日志

## 文档信息

| 项目 | 内容 |
|------|------|
| **实验编号** | {exp_id} |
| **实验名称** | {exp_name} |
| **执行日期** | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |
| **执行人** | - |
| **状态** | 进行中 |

---

## 一、执行环境

### 1.1 硬件环境

| 项目 | 配置 |
|------|------|
| CPU | {{型号}} |
| GPU | {{型号}} |
| 内存 | {{容量}} |
| 显存 | {{容量}} |

### 1.2 软件环境

| 项目 | 版本 |
|------|------|
| OS | Windows 11 |
| Python | 3.8.5 |
| PyTorch | {{版本}} |
| CUDA | {{版本}} |

---

## 二、执行参数

### 2.1 命令行参数

```bash
python src/pose/models/train_agcn.py \\
  --manifest-csv experiments/pose/data/emotiontalk_skeleton/skeleton_manifest.csv \\
  --out-dir experiments/pose/emotiontalk/agcn \\
  --seq-len 96 \\
  --epochs 20 \\
  --batch-size 16 \\
  --seed 42
```

### 2.2 配置文件

{config_str}

---

## 三、执行过程

### 3.1 时间线

| 时间 | 事件 | 耗时 | 备注 |
|------|------|------|------|
| {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 开始执行 | - | - |
| - | 数据加载完成 | - | {{样本数}} 样本 |
| - | 模型初始化完成 | - | 参数量: {{M}} |
| - | 训练完成 | - | best_epoch={{N}} |

### 3.2 训练日志

```
Epoch 1/20 [train]: loss={{loss}}, acc={{acc}}, f1={{f1}}, time={{time}}
Epoch 1/20 [val]:   loss={{loss}}, acc={{acc}}, f1={{f1}}, uar={{uar}}
...
```

### 3.3 资源使用

| 指标 | 峰值 | 平均 |
|------|------|------|
| GPU 显存 | - | - |
| GPU 利用率 | - | - |
| 训练时长 | - | - |

---

## 四、结果汇总

### 4.1 最优模型

| 项目 | 值 |
|------|-----|
| 最优 Epoch | - |
| 模型路径 | - |
| 模型大小 | - |

### 4.2 主要指标

| 指标 | Train | Val | Test |
|------|-------|-----|------|
| **ACC** | - | - | - |
| **Macro-F1** | - | - | - |
| **UAR** | - | - | - |
| **Neutral Recall** | - | - | - |

### 4.3 各类别指标

| 类别 | Precision | Recall | F1-Score | Support |
|------|-----------|--------|----------|---------|
| ang | - | - | - | - |
| sad | - | - | - | - |
| neu | - | - | - | - |
| hap | - | - | - | - |

### 4.4 混淆矩阵

```
          Predicted
          ang  sad  neu  hap
Actual
ang        -    -    -    -
sad        -    -    -    -
neu        -    -    -    -
hap        -    -    -    -
```

---

## 五、问题与解决

| 问题 | 影响 | 解决方案 | 结果 |
|------|------|----------|------|
| - | - | - | - |

---

## 六、结论与建议

### 6.1 实验结论

{{总结实验结果}}

### 6.2 改进建议

1. {{建议1}}
2. {{建议2}}

---

## 七、附件

### 7.1 输出文件清单

| 文件 | 路径 | 大小 | 说明 |
|------|------|------|------|
| best_model.pt | - | - | 最优模型 |
| history.csv | - | - | 训练历史 |
| metrics.csv | - | - | 评测指标 |

---

## 八、变更记录

| 版本 | 日期 | 变更内容 | 变更人 |
|------|------|----------|--------|
| v1.0 | {datetime.now().strftime('%Y-%m-%d')} | 初始版本 | - |
"""

    output_path.write_text(content, encoding='utf-8')
    print(f"[OK] Created experiment log: {output_path}")
    return output_path


def create_experiment_report(
    report_id: str,
    report_name: str,
    output_dir: Path,
    experiments: Optional[List[Dict]] = None,
) -> Path:
    """创建实验报告文档

    Args:
        report_id: 报告编号
        report_name: 报告名称
        output_dir: 输出目录
        experiments: 实验列表（可选）

    Returns:
        生成的文档路径
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{report_id}_report.md"

    # 生成实验矩阵
    exp_matrix = "| 实验编号 | 数据集 | 模型 | 配置 | 状态 |\n"
    exp_matrix += "|----------|--------|------|------|------|\n"
    if experiments:
        for exp in experiments:
            exp_matrix += f"| {exp.get('id', '-')} | {exp.get('dataset', '-')} | {exp.get('model', '-')} | {exp.get('config', '-')} | {exp.get('status', '-')} |\n"
    else:
        exp_matrix += "| EXP-001 | EmotionTalk | AGCN | baseline | 🔄 进行中 |\n"

    content = f"""# 实验报告

## 文档信息

| 项目 | 内容 |
|------|------|
| **报告编号** | {report_id} |
| **报告名称** | {report_name} |
| **报告日期** | {datetime.now().strftime('%Y-%m-%d')} |
| **报告人** | - |
| **版本** | v1.0 |

---

## 摘要

{{一段话总结实验目的、方法、结果和结论}}

---

## 一、实验概述

### 1.1 实验背景

{{描述实验背景和动机}}

### 1.2 实验目标

| 编号 | 目标 | 验收标准 | 达成情况 |
|------|------|----------|----------|
| G1 | Neutral Recall > 60% | 60% | - |
| G2 | ACC > 55% | 55% | - |

---

## 二、实验设计

### 2.1 实验矩阵

{exp_matrix}

### 2.2 评测指标

| 指标 | 计算方法 | 目标值 | 说明 |
|------|----------|--------|------|
| ACC | accuracy_score | >55% | 准确率 |
| Macro-F1 | f1_score(average='macro') | >50% | 宏平均 F1 |
| UAR | balanced_accuracy | >50% | 未加权平均召回率 |
| Neutral Recall | recall for 'neu' class | >60% | 中性召回率 |

---

## 三、实验结果

### 3.1 主要结果对比

| 模型 | Dataset | ACC | Macro-F1 | UAR | Neutral Recall |
|------|---------|-----|----------|-----|----------------|
| - | - | - | - | - | - |

### 3.2 消融实验结果

| 子集 | 关键点数 | ACC | Neutral Recall |
|------|----------|-----|----------------|
| full | 33 | - | - |
| upper_body | 12 | - | - |

---

## 四、结果分析

### 4.1 关键发现

1. {{发现1}}
2. {{发现2}}

### 4.2 错误分析

**主要错误类型**：

1. {{错误类型1}}
2. {{错误类型2}}

---

## 五、结论

### 5.1 实验目标达成情况

| 目标 | 目标值 | 实际值 | 达成 |
|------|--------|--------|------|
| Neutral Recall > 60% | 60% | - | - |
| ACC > 55% | 55% | - | - |

### 5.2 主要结论

1. {{结论1}}
2. {{结论2}}

### 5.3 实际应用建议

| 场景 | 推荐配置 | 预期效果 |
|------|----------|----------|
| {{场景1}} | {{配置1}} | {{效果1}} |

---

## 六、后续工作

| 任务 | 优先级 | 预计时间 |
|------|--------|----------|
| {{任务1}} | 高 | 1天 |

---

## 七、变更记录

| 版本 | 日期 | 变更内容 | 变更人 |
|------|------|----------|--------|
| v1.0 | {datetime.now().strftime('%Y-%m-%d')} | 初始版本 | - |
"""

    output_path.write_text(content, encoding='utf-8')
    print(f"[OK] Created experiment report: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Create experiment documentation")
    parser.add_argument("--type", type=str, required=True,
                        choices=["plan", "log", "report"],
                        help="Document type")
    parser.add_argument("--id", type=str, required=True,
                        help="Document ID (e.g., EXP-POSE-20260701-001)")
    parser.add_argument("--name", type=str, required=True,
                        help="Document name")
    parser.add_argument("--output-dir", type=str, default="docs/experiments",
                        help="Output directory")
    parser.add_argument("--config", type=str, default=None,
                        help="Config JSON file path (for log type)")

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    if args.type == "plan":
        create_experiment_plan(args.id, args.name, output_dir)
    elif args.type == "log":
        config = None
        if args.config:
            with open(args.config, 'r', encoding='utf-8') as f:
                config = json.load(f)
        create_experiment_log(args.id, args.name, output_dir, config)
    elif args.type == "report":
        create_experiment_report(args.id, args.name, output_dir)


if __name__ == '__main__':
    main()
