"""Audio 模态分类别能力评测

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


def read_audio_rows_from_csv(csv_path: Path) -> List[Dict[str, str]]:
    """读取音频 CSV 文件"""
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def parse_funasr_output(output, model_name: str) -> str:
    """解析 FunASR 模型输出"""
    if not output:
        return "unknown"

    first = output[0] if isinstance(output, list) else output

    if isinstance(first, dict):
        # emotion2vec 格式
        labels = first.get("labels", [])
        scores = first.get("scores", [])
        if labels and scores and len(labels) == len(scores):
            best_idx = int(np.argmax(np.asarray(scores, dtype=float)))
            return str(labels[best_idx])

        # SenseVoice 格式
        text = first.get("text", str(first))
        return _parse_sensevoice_text(text)

    return str(first)


def _parse_sensevoice_text(text: str) -> str:
    """解析 SenseVoice 文本输出"""
    text_lower = text.lower()
    if "<|happy|>" in text_lower or "happy" in text_lower:
        return "happy"
    if "<|sad|>" in text_lower or "sad" in text_lower:
        return "sad"
    if "<|angry|>" in text_lower or "angry" in text_lower:
        return "angry"
    if "<|neutral|>" in text_lower or "neutral" in text_lower:
        return "neutral"
    if "<|fear|>" in text_lower or "fear" in text_lower:
        return "fear"
    if "<|surprise|>" in text_lower or "surprise" in text_lower:
        return "surprise"
    if "<|disgust|>" in text_lower or "disgust" in text_lower:
        return "disgust"
    return text


def normalize_label(raw: str) -> str:
    """
    标准化标签：将中文标签映射到英文

    emotion2vec 输出格式：中文/英文 (如 "生气/angry")
    """
    if "/" in raw:
        # 处理 "中文/英文" 格式
        parts = raw.split("/")
        if len(parts) >= 2:
            return parts[1].strip().lower()

    # 直接映射
    label_map = {
        "生气": "angry",
        "愤怒": "angry",
        "难过": "sad",
        "悲伤": "sad",
        "开心": "happy",
        "高兴": "happy",
        "中性": "neutral",
        "恐惧": "fear",
        "害怕": "fear",
        "厌恶": "disgust",
        "惊讶": "surprise",
        "angry": "angry",
        "ang": "angry",
        "sad": "sad",
        "happy": "happy",
        "hap": "happy",
        "neutral": "neutral",
        "neu": "neutral",
        "fear": "fear",
        "fearful": "fear",
        "disgust": "disgust",
        "disgusted": "disgust",
        "surprise": "surprise",
        "surprised": "surprise",
        "<unk>": "unknown",
    }

    return label_map.get(raw.lower(), raw.lower())


def benchmark_audio_per_class(
    manifest_csv: str,
    output_dir: str,
    models: Optional[List[str]] = None,
):
    """
    运行 Audio 模态分类别评测

    Args:
        manifest_csv: 数据集 manifest CSV 路径
        output_dir: 输出目录
        models: 模型名称列表（可选，默认使用所有可用模型）
    """
    manifest_path = Path(manifest_csv)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 读取数据集
    rows = read_audio_rows_from_csv(manifest_path)
    print(f"Loaded {len(rows)} samples from {manifest_path.name}")

    # 获取数据集名称
    dataset_name = manifest_path.stem.replace("audio_", "").replace("_test", "").replace("_train", "").replace("_val", "")

    # 加载模型
    available_models = {
        "emotion2vec_plus_base": ("funasr", "iic/emotion2vec_plus_base"),
        "emotion2vec_plus_large": ("funasr", "iic/emotion2vec_plus_large"),
        "sensevoice_small": ("funasr", "iic/SenseVoiceSmall"),
        "superb_wav2vec2_er": ("transformers", "superb/wav2vec2-base-superb-er"),
    }

    if models is None:
        models = list(available_models.keys())

    all_results = {}
    for model_name in models:
        if model_name not in available_models:
            print(f"Unknown model: {model_name}, skipping")
            continue

        backend, model_id = available_models[model_name]
        print(f"\nEvaluating {model_name} ({model_id})...")

        try:
            if backend == "funasr":
                from funasr import AutoModel
                model = AutoModel(model=model_id, disable_update=True)
            elif backend == "transformers":
                from transformers import pipeline
                model = pipeline("audio-classification", model=model_id)
            else:
                print(f"Unknown backend: {backend}, skipping")
                continue
        except Exception as e:
            print(f"Failed to load {model_name}: {e}")
            continue

        # 运行推理
        y_true = []
        y_pred = []
        for row in rows:
            label_eval = row.get("label_eval") or row.get("label") or ""
            wav_path = row.get("wav_path") or row.get("audio_path") or ""

            if not label_eval or not wav_path:
                continue

            try:
                if backend == "funasr":
                    output = model.generate(input=wav_path, batch_size_s=300)
                    pred_label = parse_funasr_output(output, model_name)
                elif backend == "transformers":
                    # transformers pipeline 格式
                    result = model(wav_path)
                    if isinstance(result, list) and len(result) > 0:
                        pred_label = result[0].get("label", "unknown")
                    else:
                        pred_label = "unknown"

                # 标准化标签
                pred_label = normalize_label(pred_label)
                label_eval = normalize_label(label_eval)

                y_true.append(label_eval)
                y_pred.append(pred_label)
            except Exception as e:
                print(f"Error processing {wav_path}: {e}")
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
    summary_file = output_path / f"audio_per_class_summary_{dataset_name}.json"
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
    parser = argparse.ArgumentParser("Audio Per-Class Benchmark")
    parser.add_argument("--manifest-csv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--models", type=str, nargs="+", default=None)
    args = parser.parse_args()

    benchmark_audio_per_class(
        manifest_csv=args.manifest_csv,
        output_dir=args.output_dir,
        models=args.models,
    )
