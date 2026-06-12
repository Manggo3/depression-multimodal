"""生成分类别评测图表"""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def plot_per_class_f1(
    results: Dict,
    title: str,
    output_path: Path,
):
    """
    绘制分类别 F1 柱状图

    Args:
        results: compute_per_class_metrics 的输出
        title: 图表标题
        output_path: 输出路径
    """
    import matplotlib.pyplot as plt

    labels = list(results["per_class"].keys())
    f1_scores = [results["per_class"][label]["f1"] for label in labels]
    supports = [results["per_class"][label]["support"] for label in labels]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # 绘制 F1 柱状图
    x = np.arange(len(labels))
    width = 0.6
    bars = ax1.bar(x, f1_scores, width, label="F1 Score", color="#38bdf8")

    # 添加数值标签
    for bar, f1 in zip(bars, f1_scores):
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{f1:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    # 设置坐标轴
    ax1.set_xlabel("Emotion Category", fontsize=12)
    ax1.set_ylabel("F1 Score", fontsize=12)
    ax1.set_title(title, fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right")
    ax1.set_ylim(0, 1.1)
    ax1.grid(axis="y", alpha=0.3)

    # 添加 Support 信息
    ax2 = ax1.twinx()
    ax2.plot(x, supports, "ro-", label="Support", alpha=0.5)
    ax2.set_ylabel("Support (Sample Count)", fontsize=12)
    ax2.set_ylim(0, max(supports) * 1.2 if supports else 10)

    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(
    results: Dict,
    title: str,
    output_path: Path,
):
    """
    绘制混淆矩阵热力图

    Args:
        results: compute_per_class_metrics 的输出
        title: 图表标题
        output_path: 输出路径
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    labels = results["labels"]
    cm = results["confusion_matrix"]

    # 转换为 numpy 数组
    cm_array = np.array([[cm[t][p] for p in labels] for t in labels])

    fig, ax = plt.subplots(figsize=(10, 8))

    # 绘制热力图
    sns.heatmap(
        cm_array,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )

    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(title, fontsize=14)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_cross_dataset_comparison(
    results_list: List[Dict],
    dataset_names: List[str],
    model_name: str,
    output_path: Path,
):
    """
    绘制跨数据集类别稳定性对比图

    Args:
        results_list: 多个数据集的 compute_per_class_metrics 输出
        dataset_names: 数据集名称列表
        model_name: 模型名称
        output_path: 输出路径
    """
    import matplotlib.pyplot as plt

    # 收集所有标签
    all_labels = set()
    for results in results_list:
        all_labels.update(results["labels"])
    all_labels = sorted(all_labels)

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(all_labels))
    width = 0.8 / len(results_list)

    for i, (results, dataset_name) in enumerate(zip(results_list, dataset_names)):
        f1_scores = []
        for label in all_labels:
            if label in results["per_class"]:
                f1_scores.append(results["per_class"][label]["f1"])
            else:
                f1_scores.append(0.0)

        offset = (i - len(results_list) / 2 + 0.5) * width
        ax.bar(x + offset, f1_scores, width, label=dataset_name, alpha=0.8)

    ax.set_xlabel("Emotion Category", fontsize=12)
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title(f"{model_name} - Cross-Dataset Category Stability", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(all_labels, rotation=45, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    # 测试用例
    from src.eval.benchmark_per_class import compute_per_class_metrics

    y_true = ["angry", "happy", "neutral", "sad", "angry", "happy", "neutral", "sad"]
    y_pred = ["angry", "happy", "neutral", "angry", "angry", "happy", "neutral", "neutral"]

    results = compute_per_class_metrics(y_true, y_pred)

    output_dir = Path("experiments/test_charts")
    plot_per_class_f1(results, "Test Model - Per-Class F1", output_dir / "per_class_f1.png")
    plot_confusion_matrix(results, "Test Model - Confusion Matrix", output_dir / "confusion_matrix.png")
    print("Charts generated successfully!")
