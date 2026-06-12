"""分类别能力评测框架

保留模型原生标签，分析各模型在不同情绪类别上的识别能力。
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter

import numpy as np


def compute_per_class_metrics(
    y_true: List[str],
    y_pred: List[str],
    labels: Optional[List[str]] = None,
) -> Dict:
    """
    计算分类别指标

    Args:
        y_true: 真实标签列表
        y_pred: 预测标签列表
        labels: 标签列表（可选，若为 None 则自动推断）

    Returns:
        包含分类别指标的字典
    """
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))

    # 计算每个类别的指标
    per_class = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        support = sum(1 for t in y_true if t == label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    # 计算总体指标
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    total = len(y_true)
    accuracy = correct / total if total > 0 else 0.0

    # 计算 macro 平均
    macro_precision = np.mean([v["precision"] for v in per_class.values()])
    macro_recall = np.mean([v["recall"] for v in per_class.values()])
    macro_f1 = np.mean([v["f1"] for v in per_class.values()])

    # 计算 weighted 平均
    supports = [v["support"] for v in per_class.values()]
    if sum(supports) > 0:
        weighted_precision = np.average(
            [v["precision"] for v in per_class.values()],
            weights=supports
        )
        weighted_recall = np.average(
            [v["recall"] for v in per_class.values()],
            weights=supports
        )
        weighted_f1 = np.average(
            [v["f1"] for v in per_class.values()],
            weights=supports
        )
    else:
        weighted_precision = 0.0
        weighted_recall = 0.0
        weighted_f1 = 0.0

    # 计算 UAR (Unweighted Average Recall)
    uar = macro_recall

    # 生成混淆矩阵
    confusion_matrix = {}
    for t_label in labels:
        confusion_matrix[t_label] = {}
        for p_label in labels:
            confusion_matrix[t_label][p_label] = sum(
                1 for t, p in zip(y_true, y_pred) if t == t_label and p == p_label
            )

    return {
        "per_class": per_class,
        "overall": {
            "accuracy": round(accuracy, 4),
            "macro_precision": round(macro_precision, 4),
            "macro_recall": round(macro_recall, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_precision": round(weighted_precision, 4),
            "weighted_recall": round(weighted_recall, 4),
            "weighted_f1": round(weighted_f1, 4),
            "uar": round(uar, 4),
            "total_samples": total,
            "correct_samples": correct,
        },
        "confusion_matrix": confusion_matrix,
        "labels": labels,
    }


def save_per_class_results(
    results: Dict,
    output_dir: Path,
    model_name: str,
    dataset_name: str,
):
    """
    保存分类别评测结果

    Args:
        results: compute_per_class_metrics 的输出
        output_dir: 输出目录
        model_name: 模型名称
        dataset_name: 数据集名称
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存完整结果为 JSON
    output_file = output_dir / f"{model_name}_{dataset_name}_per_class.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 保存分类别结果为 CSV
    csv_file = output_dir / f"{model_name}_{dataset_name}_per_class.csv"
    with open(csv_file, "w", encoding="utf-8") as f:
        f.write("label,precision,recall,f1,support,tp,fp,fn\n")
        for label, metrics in results["per_class"].items():
            f.write(f"{label},{metrics['precision']},{metrics['recall']},{metrics['f1']},{metrics['support']},{metrics['tp']},{metrics['fp']},{metrics['fn']}\n")

    # 保存混淆矩阵为 CSV
    cm_file = output_dir / f"{model_name}_{dataset_name}_confusion_matrix.csv"
    labels = results["labels"]
    with open(cm_file, "w", encoding="utf-8") as f:
        f.write("true\\pred," + ",".join(labels) + "\n")
        for t_label in labels:
            row = [str(results["confusion_matrix"][t_label].get(p_label, 0)) for p_label in labels]
            f.write(f"{t_label},{','.join(row)}\n")

    return output_file, csv_file, cm_file


def analyzeStrengthsAndWeaknesses(results: Dict) -> Dict:
    """
    分析优势类别和薄弱类别

    Args:
        results: compute_per_class_metrics 的输出

    Returns:
        包含优势类别和薄弱类别的分析结果
    """
    per_class = results["per_class"]

    # 按 F1 排序
    sorted_by_f1 = sorted(per_class.items(), key=lambda x: x[1]["f1"], reverse=True)

    # 按 Recall 排序
    sorted_by_recall = sorted(per_class.items(), key=lambda x: x[1]["recall"], reverse=True)

    # 找出优势类别（F1 最高的）
    strengths = sorted_by_f1[:3]

    # 找出薄弱类别（F1 最低的）
    weaknesses = sorted_by_f1[-3:]

    # 找出最容易混淆的类别对
    confusion_pairs = []
    cm = results["confusion_matrix"]
    labels = results["labels"]
    for t_label in labels:
        for p_label in labels:
            if t_label != p_label and cm[t_label][p_label] > 0:
                confusion_pairs.append({
                    "true": t_label,
                    "predicted": p_label,
                    "count": cm[t_label][p_label],
                    "rate": round(cm[t_label][p_label] / per_class[t_label]["support"], 4) if per_class[t_label]["support"] > 0 else 0,
                })
    confusion_pairs.sort(key=lambda x: x["count"], reverse=True)

    return {
        "strengths": [{"label": l, **m} for l, m in strengths],
        "weaknesses": [{"label": l, **m} for l, m in weaknesses],
        "top_confusion_pairs": confusion_pairs[:10],
    }


if __name__ == "__main__":
    # 测试用例
    y_true = ["angry", "happy", "neutral", "sad", "angry", "happy", "neutral", "sad"]
    y_pred = ["angry", "happy", "neutral", "angry", "angry", "happy", "neutral", "neutral"]

    results = compute_per_class_metrics(y_true, y_pred)
    analysis = analyzeStrengthsAndWeaknesses(results)

    print("Overall metrics:")
    for k, v in results["overall"].items():
        print(f"  {k}: {v}")

    print("\nPer-class metrics:")
    for label, metrics in results["per_class"].items():
        print(f"  {label}: P={metrics['precision']}, R={metrics['recall']}, F1={metrics['f1']}, Support={metrics['support']}")

    print("\nStrengths:")
    for s in analysis["strengths"]:
        print(f"  {s['label']}: F1={s['f1']}")

    print("\nWeaknesses:")
    for w in analysis["weaknesses"]:
        print(f"  {w['label']}: F1={w['f1']}")

    print("\nTop confusion pairs:")
    for c in analysis["top_confusion_pairs"][:5]:
        print(f"  {c['true']} -> {c['predicted']}: {c['count']} ({c['rate']:.1%})")
