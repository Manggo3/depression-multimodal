"""
带标签的语音情绪识别模型 benchmark。

在 EmotionTalk 音频数据集上运行 4 个模型的免微调评测，
输出 ACC/F1/RTF/显存等指标。
"""
import argparse
import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ModelSpec:
    name: str
    backend: str  # "transformers" | "funasr"
    model_id: str


DEFAULT_MODELS: List[ModelSpec] = [
    ModelSpec("emotion2vec_plus_base", "funasr", "iic/emotion2vec_plus_base"),
    ModelSpec("emotion2vec_plus_large", "funasr", "iic/emotion2vec_plus_large"),
    ModelSpec("sensevoice_small", "funasr", "iic/SenseVoiceSmall"),
    ModelSpec("superb_wav2vec2_er", "transformers", "superb/wav2vec2-base-superb-er"),
]


# 模型输出标签到 4 类评估标签的映射
MODEL_LABEL_MAPS = {
    # emotion2vec_plus 系列
    "emotion2vec_plus_base": {
        "angry": "angry",
        "happy": "happy",
        "neutral": "neutral",
        "sad": "sad",
        "disgusted": "angry",  # 近似映射
        "fearful": "sad",  # 近似映射
        "surprised": "happy",  # 近似映射
        "unknown": None,
    },
    "emotion2vec_plus_large": {
        "angry": "angry",
        "happy": "happy",
        "neutral": "neutral",
        "sad": "sad",
        "disgusted": "angry",
        "fearful": "sad",
        "surprised": "happy",
        "unknown": None,
    },
    # SenseVoice
    "sensevoice_small": {
        "angry": "angry",
        "happy": "happy",
        "neutral": "neutral",
        "sad": "sad",
        "disgust": "angry",
        "fear": "sad",
        "surprise": "happy",
        "unknown": None,
    },
    # superb wav2vec2
    "superb_wav2vec2_er": {
        "angry": "angry",
        "happy": "happy",
        "neutral": "neutral",
        "sad": "sad",
        # 缩写形式（CSEMOTIONS 等数据集上可能出现）
        "ang": "angry",
        "hap": "happy",
        "neu": "neutral",
        "sad": "sad",
        "disgust": "angry",
        "fear": "sad",
        "surprise": "happy",
        "unknown": None,
    },
}


def get_audio_duration_seconds(audio_path: Path) -> float:
    try:
        import soundfile as sf
        info = sf.info(str(audio_path))
        return float(info.duration)
    except ImportError:
        pass

    # fallback: use torchaudio.load
    import torchaudio
    try:
        # Try new API first
        info = torchaudio.info(str(audio_path))
        return float(info.num_frames) / info.sample_rate
    except AttributeError:
        pass

    # Older torchaudio API
    waveform, sample_rate = torchaudio.load(str(audio_path))
    return waveform.shape[1] / sample_rate


def model_size_from_torch(model) -> Tuple[Optional[int], Optional[float]]:
    if model is None:
        return None, None
    total_params = 0
    total_bytes = 0
    for p in model.parameters():
        total_params += int(p.numel())
        total_bytes += int(p.numel() * p.element_size())
    mb = total_bytes / (1024 * 1024)
    return total_params, mb


def load_transformers_model(model_id: str):
    from transformers import pipeline

    clf = pipeline("audio-classification", model=model_id)
    params, mem_mb = model_size_from_torch(clf.model)
    return clf, params, mem_mb


def predict_transformers(clf, audio_path: Path) -> Tuple[str, float]:
    """使用 transformers pipeline 预测，支持 soundfile 回退。"""
    import soundfile as sf
    import numpy as np

    try:
        # 先尝试直接使用文件路径
        preds = clf(str(audio_path))
    except Exception:
        # 回退：使用 soundfile 读取音频波形再送入 pipeline
        try:
            audio_array, sample_rate = sf.read(str(audio_path))
            # transformers pipeline 接受 dict 格式的输入
            preds = clf({"array": audio_array, "sampling_rate": sample_rate})
        except Exception:
            return "error", 0.0

    if not preds:
        return "unknown", 0.0
    best = max(preds, key=lambda x: float(x.get("score", 0.0)))
    return str(best.get("label", "unknown")), float(best.get("score", 0.0))


def load_funasr_model(model_id: str):
    from funasr import AutoModel

    # disable updates to avoid side effects in benchmark runs
    model = AutoModel(model=model_id, disable_update=True)
    params, mem_mb = model_size_from_torch(getattr(model, "model", None))
    return model, params, mem_mb


def parse_funasr_result(output) -> Tuple[str, float]:
    """解析 funasr 模型输出，提取标签和置信度。

    支持多种输出格式：
    1. 简单 dict: {"emotion": "happy", "score": 0.9} 或 {"label": "happy"}
    2. emotion2vec v2: {"labels": ["生气/angry", ...], "scores": [0.99, ...]}
    3. SenseVoice: {"text": "<|zh|><|NEUTRAL|><|Speech|><|woitn|>..."}
    4. 纯字符串标签
    """
    if isinstance(output, list) and output:
        first = output[0]
    else:
        first = output

    if isinstance(first, dict):
        # 格式 1: emotion2vec v2 - labels/scores 列表
        if "labels" in first and "scores" in first:
            labels = first["labels"]
            scores = first["scores"]
            if labels and scores:
                best_idx = max(range(len(scores)), key=lambda i: scores[i])
                if best_idx < len(labels):
                    label = str(labels[best_idx])
                    score = float(scores[best_idx])
                    # 处理中文+英文标签格式: "生气/angry" -> "angry"
                    if "/" in label:
                        label = label.split("/")[-1].strip()
                    return label, score

        # 格式 2: 简单 key-value
        for key in ("emotion", "label", "text"):
            if key in first:
                label = str(first[key])
                score = float(first.get("score", first.get("confidence", 0.0)))
                return label, score

    # 格式 3: 纯字符串，尝试提取中文+英文格式
    raw_str = str(first)
    if "/" in raw_str and not raw_str.startswith("{"):
        # e.g. "中立/neutral"
        parts = raw_str.split("/")
        if len(parts) == 2:
            return parts[-1].strip(), 0.0

    return raw_str, 0.0


def predict_funasr(model, audio_path: Path) -> Tuple[str, float]:
    output = model.generate(input=str(audio_path))
    return parse_funasr_result(output)


def map_model_label(model_name: str, raw_label: str) -> Optional[str]:
    """将模型原始输出映射到评估标签。

    支持多种输入格式：
    - 纯英文: "angry", "happy", "neutral", "sad"
    - 中文+英文: "生气/angry", "中立/neutral"
    - SenseVoice 标签: "<|NEUTRAL|>", "<|ANGRY|>", "<|HAPPY|>", "<|SAD|>"
    - 中文标签: "愤怒", "开心", "中立", "难过"
    """
    label_str = str(raw_label).strip()

    # 1. 尝试从 SenseVoice 格式提取: <|NEUTRAL|>
    import re
    sv_match = re.search(r'<\|(ANGRY|HAPPY|NEUTRAL|SAD|ANGRY|HAPPY|NEUTRAL|SAD)\|>', label_str, re.IGNORECASE)
    if sv_match:
        sv_label = sv_match.group(1).lower()
        sv_map = {"angry": "angry", "happy": "happy", "neutral": "neutral", "sad": "sad"}
        return sv_map.get(sv_label, None)

    # 2. 处理中文+英文格式: "生气/angry" -> "angry"
    if "/" in label_str and not label_str.startswith("{") and not label_str.startswith("<"):
        parts = label_str.split("/")
        if len(parts) >= 2:
            label_str = parts[-1].strip()

    # 3. 中文标签映射
    cn_map = {
        "生气": "angry", "愤怒": "angry",
        "开心": "happy", "高兴": "happy",
        "中立": "neutral", "中性": "neutral",
        "难过": "sad", "悲伤": "sad",
        "厌恶": "angry", "恐惧": "sad", "惊讶": "happy", "惊喜": "happy",
    }
    label_lower = label_str.lower()
    if label_lower in cn_map:
        return cn_map[label_lower]

    # 4. 使用模型特定的标签映射
    if model_name in MODEL_LABEL_MAPS:
        mapping = MODEL_LABEL_MAPS[model_name]
        return mapping.get(label_lower, None)

    # 5. 直接匹配 4 类标签
    if label_lower in {"happy", "neutral", "sad", "angry"}:
        return label_lower

    return None


def load_audio_manifest(csv_path: Path) -> List[Dict]:
    """加载音频 manifest CSV。"""
    rows = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def compute_metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict:
    """计算分类指标。"""
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    # 过滤掉预测为 None 的样本
    valid_pairs = [(t, p) for t, p in zip(y_true, y_pred) if p is not None]
    if not valid_pairs:
        return {"accuracy": 0.0, "f1_macro": 0.0, "f1_per_class": {}}

    y_true_filtered = [t for t, p in valid_pairs]
    y_pred_filtered = [p for t, p in valid_pairs]

    acc = accuracy_score(y_true_filtered, y_pred_filtered)
    f1 = f1_score(y_true_filtered, y_pred_filtered, average="macro", labels=labels, zero_division=0)

    # 每个类别的 F1
    f1_per_class = {}
    report = classification_report(y_true_filtered, y_pred_filtered, labels=labels, zero_division=0, output_dict=True)
    for label in labels:
        f1_per_class[label] = report.get(label, {}).get("f1-score", 0.0)

    return {
        "accuracy": acc,
        "f1_macro": f1,
        "f1_per_class": f1_per_class,
        "num_valid_samples": len(valid_pairs),
        "num_total_samples": len(y_true),
    }


def benchmark_one_model(
    spec: ModelSpec,
    audio_rows: List[Dict],
    max_samples: int = 0,
) -> Dict:
    """对单个模型进行 benchmark。"""
    if max_samples > 0:
        audio_rows = audio_rows[:max_samples]

    t_load0 = time.perf_counter()
    backend_error = ""
    model_obj = None
    params = None
    mem_mb = None

    try:
        if spec.backend == "transformers":
            model_obj, params, mem_mb = load_transformers_model(spec.model_id)
        elif spec.backend == "funasr":
            model_obj, params, mem_mb = load_funasr_model(spec.model_id)
        else:
            raise ValueError(f"Unsupported backend: {spec.backend}")
    except Exception as e:
        backend_error = f"load_failed: {e}"
    load_seconds = time.perf_counter() - t_load0

    file_results = []
    infer_seconds_total = 0.0
    audio_seconds_total = 0.0
    y_true = []
    y_pred = []

    if not backend_error:
        for row in audio_rows:
            audio_path = Path(row["wav_path"])
            if not audio_path.exists():
                continue

            try:
                dur = get_audio_duration_seconds(audio_path)
            except Exception as e:
                # fallback: get duration from JSON metadata
                dur = None
                # Construct JSON path from wav path
                # wav: .../Audio/wav/G00001/.../xxx.wav
                # json: .../Audio/json/G00001/.../xxx.json
                json_path_str = str(audio_path).replace("/wav/", "/json/").replace("\\wav\\", "\\json\\")
                if json_path_str.endswith(".wav"):
                    json_path_str = json_path_str[:-4] + ".json"
                json_path = Path(json_path_str)
                if json_path.exists():
                    try:
                        import json as json_lib
                        data = json_lib.loads(json_path.read_text(encoding="utf-8"))
                        paragraphs = data.get("paragraphs", {})
                        dur = float(paragraphs.get("duration", 0))
                    except Exception:
                        pass
                if dur is None or dur <= 0:
                    print(f"[WARN] Failed to get duration for {audio_path}: {e}")
                    continue

            t0 = time.perf_counter()
            try:
                if spec.backend == "transformers":
                    raw_label, score = predict_transformers(model_obj, audio_path)
                else:
                    raw_label, score = predict_funasr(model_obj, audio_path)
                err = ""
            except Exception as e:
                raw_label, score = "error", 0.0
                err = str(e)
            t1 = time.perf_counter()

            infer_t = t1 - t0
            eval_label = map_model_label(spec.name, raw_label)

            infer_seconds_total += infer_t
            audio_seconds_total += dur
            y_true.append(row["label_eval"])
            y_pred.append(eval_label)

            file_results.append({
                "utt_id": row["utt_id"],
                "wav_path": str(audio_path),
                "audio_seconds": round(dur, 4),
                "infer_seconds": round(infer_t, 4),
                "rtf": round(infer_t / max(dur, 1e-6), 4),
                "label_true": row["label_eval"],
                "label_raw": row["label_raw"],
                "pred_raw": raw_label,
                "pred_eval": eval_label,
                "pred_score": round(float(score), 6),
                "error": err,
            })

    # 计算指标
    all_labels = ["happy", "neutral", "sad", "angry"]
    metrics = compute_metrics(y_true, y_pred, all_labels)

    avg_infer = infer_seconds_total / max(len(file_results), 1)
    fps = len(file_results) / max(infer_seconds_total, 1e-6)
    rtf = infer_seconds_total / max(audio_seconds_total, 1e-6)

    return {
        "model_name": spec.name,
        "backend": spec.backend,
        "model_id": spec.model_id,
        "status": "ok" if not backend_error else "failed",
        "error": backend_error,
        "load_seconds": round(load_seconds, 4),
        "param_count": params,
        "param_memory_mb": None if mem_mb is None else round(mem_mb, 3),
        "num_samples": len(audio_rows),
        "num_valid_predictions": metrics.get("num_valid_samples", 0),
        "total_audio_seconds": round(audio_seconds_total, 4),
        "total_infer_seconds": round(infer_seconds_total, 4),
        "avg_infer_seconds_per_sample": round(avg_infer, 4),
        "files_per_second": round(fps, 4),
        "rtf_total": round(rtf, 4),
        "accuracy": round(metrics.get("accuracy", 0.0), 4),
        "f1_macro": round(metrics.get("f1_macro", 0.0), 4),
        "f1_per_class": {k: round(v, 4) for k, v in metrics.get("f1_per_class", {}).items()},
        "file_results": file_results,
    }


def parse_args():
    parser = argparse.ArgumentParser("Run audio SER benchmark with labels.")
    parser.add_argument(
        "--audio-csv",
        type=str,
        default="datasets/emotiontalk/manifests/audio_emotiontalk_4class.csv",
        help="CSV file with audio paths and labels.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Max samples to process. 0 = all.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="experiments/audio/benchmark",
        help="Output directory for results.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="If set, load {split} split instead of full CSV.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Dataset name for output file naming. Auto-detected from CSV path if not set.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 确定 CSV 路径
    if args.split:
        csv_path = Path(args.audio_csv)
        # If using --split and the CSV path is the default EmotionTalk one, use the split convention
        stem = csv_path.stem  # e.g. "audio_emotiontalk_4class"
        parent = csv_path.parent
        csv_path = parent / f"{stem}_{args.split}.csv"
    else:
        csv_path = Path(args.audio_csv)

    if not csv_path.exists():
        raise FileNotFoundError(f"Audio CSV not found: {csv_path}")

    # 确定 dataset name
    if args.dataset_name:
        dataset_name = args.dataset_name
    else:
        # 从 CSV 文件名推断 dataset name
        csv_stem = csv_path.stem  # e.g. "audio_emotiontalk_4class_test" or "audio_csemotions_4class"
        if "emotiontalk" in csv_stem.lower():
            dataset_name = "emotiontalk"
        elif "csemotions" in csv_stem.lower():
            dataset_name = "csemotions"
        else:
            dataset_name = csv_stem.replace("audio_", "").replace("_4class", "")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Dataset: {dataset_name}")
    print(f"[INFO] Loading manifest: {csv_path}")
    audio_rows = load_audio_manifest(csv_path)
    print(f"[INFO] Loaded {len(audio_rows)} samples")

    if args.max_samples > 0:
        audio_rows = audio_rows[:args.max_samples]
        print(f"[INFO] Limited to {len(audio_rows)} samples")

    all_results = []
    for spec in DEFAULT_MODELS:
        print(f"\n[Benchmark] {spec.name} ({spec.backend}) ...")
        res = benchmark_one_model(spec, audio_rows, max_samples=0)
        all_results.append(res)

        status_icon = "OK" if res["status"] == "ok" else "FAIL"
        print(f"  {status_icon} status={res['status']}")
        if res["status"] == "ok":
            print(f"  ACC={res['accuracy']:.4f}, F1={res['f1_macro']:.4f}")
            print(f"  RTF={res['rtf_total']:.4f}, load={res['load_seconds']}s")
            print(f"  F1/class: {res['f1_per_class']}")
        else:
            print(f"  Error: {res['error']}")

    # 保存汇总结果
    summary_keys = [
        "model_name", "backend", "model_id", "status", "error",
        "param_count", "param_memory_mb", "load_seconds",
        "num_samples", "num_valid_predictions",
        "total_audio_seconds", "total_infer_seconds", "avg_infer_seconds_per_sample",
        "files_per_second", "rtf_total",
        "accuracy", "f1_macro", "f1_per_class",
    ]
    summary_csv = out_dir / f"{dataset_name}_audio_benchmark_summary.csv"
    with summary_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_keys)
        writer.writeheader()
        for r in all_results:
            row = {k: r.get(k, "") for k in summary_keys}
            row["f1_per_class"] = str(row["f1_per_class"])
            writer.writerow(row)
    print(f"\n[Saved] Summary: {summary_csv}")

    # 保存详细结果
    detail_json = out_dir / f"{dataset_name}_audio_benchmark_details.json"
    detail_json.write_text(
        json.dumps({
            "dataset_name": dataset_name,
            "audio_csv": str(csv_path),
            "num_samples": len(audio_rows),
            "models": [r["model_name"] for r in all_results],
            "results": all_results,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"[Saved] Details: {detail_json}")

    print("\n[DONE]")


if __name__ == "__main__":
    main()