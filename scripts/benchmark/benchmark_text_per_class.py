"""Text 模态分类别能力评测

保留模型原生标签，分析各模型在不同情绪类别上的识别能力。
"""
import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

import numpy as np

from src.eval.benchmark_per_class import (
    compute_per_class_metrics,
    save_per_class_results,
    analyzeStrengthsAndWeaknesses,
)


def read_text_rows_from_csv(csv_path: Path) -> List[Dict[str, str]]:
    """读取文本 CSV 文件"""
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def normalize_text_label(label: str, model_name: str) -> str:
    """
    标准化文本模型输出标签

    Chinese-Emotion: LABEL_0-7 → 中文情绪名
    Erlangshen: Positive/Negative → positive/negative
    """
    label = label.strip()

    # Chinese-Emotion 标签映射 (基于模型官方定义: https://huggingface.co/Johnson8187/Chinese-Emotion)
    chinese_emotion_map = {
        "LABEL_0": "neutral",   # 平淡語氣 (Neutral tone)
        "LABEL_1": "neutral",   # 關切語調 (Concerned tone)
        "LABEL_2": "positive",  # 開心語調 (Happy tone)
        "LABEL_3": "negative",  # 憤怒語調 (Angry tone)
        "LABEL_4": "negative",  # 悲傷語調 (Sad tone)
        "LABEL_5": "neutral",   # 疑問語調 (Questioning tone)
        "LABEL_6": "neutral",   # 驚奇語調 (Surprised tone)
        "LABEL_7": "negative",  # 厭惡語調 (Disgusted tone)
    }

    # Erlangshen 标签映射（大写→小写）
    erlangshen_map = {
        "Positive": "positive",
        "Negative": "negative",
        "Neutral": "neutral",
    }

    # WJL110 标签映射 (基于模型官方定义: https://huggingface.co/WJL110/emotion-classifier)
    wjl110_map = {
        "LABEL_0": "positive",  # 快乐
        "LABEL_1": "negative",  # 愤怒
        "LABEL_2": "negative",  # 悲伤
    }

    # UER JD Binary 标签映射
    uer_jd_binary_map = {
        "negative (stars 1, 2 and 3)": "negative",
        "positive (stars 4 and 5)": "positive",
    }

    # UER Dianping 标签映射
    uer_dianping_map = {
        "negative (stars 1, 2 and 3)": "negative",
        "positive (stars 4 and 5)": "positive",
    }

    # UER JD Full 标签映射
    uer_jd_full_map = {
        "star 1": "negative",
        "star 2": "negative",
        "star 3": "neutral",
        "star 4": "positive",
        "star 5": "positive",
    }

    if model_name == "chinese_emotion":
        return chinese_emotion_map.get(label, label.lower())
    elif model_name in ["erlangshen_110m", "erlangshen_330m"]:
        return erlangshen_map.get(label, label.lower())
    elif model_name == "wjl110":
        return wjl110_map.get(label, label.lower())
    elif model_name == "uer_jd_binary":
        return uer_jd_binary_map.get(label, label.lower())
    elif model_name == "uer_dianping":
        return uer_dianping_map.get(label, label.lower())
    elif model_name == "uer_jd_full":
        return uer_jd_full_map.get(label, label.lower())
    else:
        return label.lower()


def benchmark_text_per_class(
    manifest_csv: str,
    output_dir: str,
    models: Optional[List[str]] = None,
):
    """
    运行 Text 模态分类别评测

    Args:
        manifest_csv: 数据集 manifest CSV 路径
        output_dir: 输出目录
        models: 模型名称列表（可选）
    """
    manifest_path = Path(manifest_csv)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 读取数据集
    rows = read_text_rows_from_csv(manifest_path)
    print(f"Loaded {len(rows)} samples from {manifest_path.name}")

    # 获取数据集名称
    dataset_name = manifest_path.stem.replace("text_", "").replace("_test", "").replace("_train", "").replace("_val", "")

    # 加载模型
    from transformers import pipeline

    available_models = {
        "chinese_emotion": "Johnson8187/Chinese-Emotion",
        "erlangshen_110m": "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment",
        "erlangshen_330m": "IDEA-CCNL/Erlangshen-Roberta-330M-Sentiment",
        "wjl110": "WJL110/emotion-classifier",
        "uer_jd_binary": "uer/roberta-base-finetuned-jd-binary-chinese",
        "uer_dianping": "uer/roberta-base-finetuned-dianping-chinese",
        "uer_jd_full": "uer/roberta-base-finetuned-jd-full-chinese",
    }

    if models is None:
        models = list(available_models.keys())

    all_results = {}
    for model_name in models:
        if model_name not in available_models:
            print(f"Unknown model: {model_name}, skipping")
            continue

        model_id = available_models[model_name]
        print(f"\nEvaluating {model_name} ({model_id})...")

        try:
            clf = pipeline("text-classification", model=model_id, top_k=None)
        except Exception as e:
            print(f"Failed to load {model_name}: {e}")
            continue

        # 运行推理
        y_true = []
        y_pred = []
        for row in rows:
            label_eval = row.get("label_eval") or row.get("label") or ""
            text = row.get("text") or row.get("utterance") or ""

            if not label_eval or not text:
                continue

            try:
                output = clf(text)
                if isinstance(output, list) and isinstance(output[0], list):
                    output = output[0]
                best = max(output, key=lambda x: x["score"])
                pred_label = best["label"]

                # 标准化标签
                pred_label = normalize_text_label(pred_label, model_name)
                label_eval = label_eval.lower()

                y_true.append(label_eval)
                y_pred.append(pred_label)
            except Exception as e:
                print(f"Error processing text: {e}")
                continue

        # 计算分类别指标
        results = compute_per_class_metrics(y_true, y_pred)

        # 分析优势和薄弱类别
        analysis = analyzeStrengthsAndWeaknesses(results)

        # 保存结果
        save_per_class_results(results, output_path, model_name, dataset_name)

        all_results[model_name] = {
            "results": results,
            "analysis": analysis,
        }

        print(f"  Accuracy: {results['overall']['accuracy']:.4f}")
        print(f"  Macro F1: {results['overall']['macro_f1']:.4f}")
        print(f"  UAR: {results['overall']['uar']:.4f}")

    # 保存汇总结果
    summary_file = output_path / f"text_per_class_summary_{dataset_name}.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        summary = {}
        for model_name, data in all_results.items():
            summary[model_name] = {
                "overall": data["results"]["overall"],
                "strengths": data["analysis"]["strengths"],
                "weaknesses": data["analysis"]["weaknesses"],
            }
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to {output_path}")
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Text Per-Class Benchmark")
    parser.add_argument("--manifest-csv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--models", type=str, nargs="+", default=None)
    args = parser.parse_args()

    benchmark_text_per_class(
        manifest_csv=args.manifest_csv,
        output_dir=args.output_dir,
        models=args.models,
    )
