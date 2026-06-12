"""生成 v3 分类别能力评测报告"""
import json
from pathlib import Path
from typing import Dict, List


def generate_per_class_report(
    results_dir: Path,
    output_path: Path,
):
    """
    生成分类别能力评测报告

    Args:
        results_dir: 结果目录
        output_path: 输出路径
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = []
    report.append("# 四模态分类别能力评测报告 v3\n")
    report.append("## 1. 研究目的\n")
    report.append("本报告分析各模态候选模型在不同情绪类别上的识别能力，保留模型原生标签，不做统一映射。\n")

    # 收集所有模态的结果
    all_results = {}
    for modality in ["audio", "face", "text", "pose"]:
        modality_dir = results_dir / modality
        if not modality_dir.exists():
            continue

        report.append(f"\n## {modality.capitalize()} 模态\n")

        for model_file in modality_dir.glob("*_per_class.json"):
            model_name = model_file.stem.replace("_per_class", "")

            with open(model_file, "r", encoding="utf-8") as f:
                results = json.load(f)

            report.append(f"\n### {model_name}\n")
            report.append(f"#### 总体指标\n")
            report.append(f"- Accuracy: {results['overall']['accuracy']:.4f}")
            report.append(f"- Macro F1: {results['overall']['macro_f1']:.4f}")
            report.append(f"- UAR: {results['overall']['uar']:.4f}")
            report.append(f"- 总样本数: {results['overall']['total_samples']}")

            report.append(f"\n#### 分类别指标\n")
            report.append("| 类别 | Precision | Recall | F1 | Support |")
            report.append("|------|-----------|--------|----|---------|")
            for label, metrics in results["per_class"].items():
                report.append(f"| {label} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} | {metrics['support']} |")

            report.append(f"\n#### 混淆矩阵\n")
            labels = results["labels"]
            report.append("| 真实\\预测 | " + " | ".join(labels) + " |")
            report.append("|-----------|" + "|".join(["---"] * len(labels)) + "|")
            for t_label in labels:
                row = [str(results["confusion_matrix"][t_label].get(p_label, 0)) for p_label in labels]
                report.append(f"| {t_label} | " + " | ".join(row) + " |")

    # 保存报告
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print(f"Report saved to {output_path}")
    return output_path


if __name__ == "__main__":
    results_dir = Path("experiments/per_class")
    output_path = Path("docs/v3/v3_per_class_report.md")
    generate_per_class_report(results_dir, output_path)
