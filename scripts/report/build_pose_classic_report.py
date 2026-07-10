# -*- coding: utf-8 -*-
"""Build a short markdown report for traditional pose classifiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TASK_TITLES = {
    "three_class": "上半身三分类情绪",
    "negative_risk_binary": "负向风险二分类",
    "four_class": "四分类情绪",
    "neutral_binary": "上半身三分类情绪",
}


def main():
    parser = argparse.ArgumentParser("Build a traditional pose report")
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--out-md", type=str, required=True)
    args = parser.parse_args()

    model_dir = Path(args.model_dir).expanduser().resolve()
    out_md = Path(args.out_md).expanduser().resolve()
    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    task_name = metrics.get("task", "unknown")
    task_title = TASK_TITLES.get(task_name, task_name)

    lines = [
        "# Pose 传统特征模型结果",
        "",
        f"- 模型: `{metrics['model_name']}`",
        f"- 任务: `{task_title}` (`{task_name}`)",
        f"- 特征数: `{metrics['num_features']}`",
        f"- 训练样本: `{metrics['train_rows']}`",
        f"- 验证样本: `{metrics['val_rows']}`",
        f"- 测试样本: `{metrics['test_rows']}`",
        "",
        "## Validation",
        "",
        f"- ACC: `{metrics['val_metrics']['accuracy']:.4f}`",
        f"- Macro-F1: `{metrics['val_metrics']['macro_f1']:.4f}`",
        f"- UAR: `{metrics['val_metrics']['uar']:.4f}`",
        "",
        "## Test",
        "",
        f"- ACC: `{metrics['test_metrics']['accuracy']:.4f}`",
        f"- Macro-F1: `{metrics['test_metrics']['macro_f1']:.4f}`",
        f"- UAR: `{metrics['test_metrics']['uar']:.4f}`",
        "",
        "## Top Features",
        "",
    ]
    for item in metrics.get("top_features", [])[:10]:
        lines.append(f"- `{item['feature']}`: `{item['importance']:.6f}`")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_md)


if __name__ == "__main__":
    main()
