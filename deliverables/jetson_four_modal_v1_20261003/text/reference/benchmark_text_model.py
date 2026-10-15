import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass


@dataclass
class ModelSpec:
    name: str
    model_id: str


DEFAULT_MODELS = [
    ModelSpec("erlangshen_110m", "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"),
    ModelSpec("erlangshen_330m", "IDEA-CCNL/Erlangshen-Roberta-330M-Sentiment"),
    ModelSpec("uer_jd_binary", "uer/roberta-base-finetuned-jd-binary-chinese"),
    ModelSpec("uer_dianping", "uer/roberta-base-finetuned-dianping-chinese"),
    ModelSpec("uer_jd_full", "uer/roberta-base-finetuned-jd-full-chinese"),
    ModelSpec("wjl110_emotion_classifier", "WJL110/emotion-classifier"),
    ModelSpec("johnson8187_chinese_emotion", "Johnson8187/Chinese-Emotion"),
]


def parse_models(models_json: str) -> List[ModelSpec]:
    if not models_json.strip():
        return DEFAULT_MODELS
    data = json.loads(models_json)
    return [ModelSpec(x["name"], x["model_id"]) for x in data]


def read_data(path: Path, text_col: str, label_col: str) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    rows: List[Dict[str, str]] = []
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if text_col not in r:
                    continue
                rows.append(
                    {
                        "text": str(r.get(text_col, "")),
                        "label": str(r.get(label_col, "")) if label_col else "",
                    }
                )
    elif path.suffix.lower() == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append(
                {
                    "text": str(r.get(text_col, "")),
                    "label": str(r.get(label_col, "")) if label_col else "",
                }
            )
    else:
        raise ValueError("Data file must be .csv or .jsonl")
    rows = [r for r in rows if r["text"].strip()]
    if not rows:
        raise RuntimeError("No valid text rows found.")
    return rows


def model_size(model) -> (int, float):
    total = 0
    total_bytes = 0
    for p in model.parameters():
        total += int(p.numel())
        total_bytes += int(p.numel() * p.element_size())
    return total, total_bytes / (1024 * 1024)


def normalize_label(label: str) -> str:
    s = str(label).strip().lower()
    if s in {"positive", "pos", "praise"}:
        return "positive"
    if s in {"negative", "neg"}:
        return "negative"
    if s.startswith("positive "):
        return "positive"
    if s.startswith("negative "):
        return "negative"
    if s in {"neutral", "3"}:
        return "neutral"
    if s.startswith("star 1") or s.startswith("star 2"):
        return "negative"
    if s.startswith("star 3"):
        return "neutral"
    if s.startswith("star 4") or s.startswith("star 5"):
        return "positive"
    if s in {"joy", "happy", "gratitude", "love"}:
        return "positive"
    if s in {"sad", "sadness", "angry", "anger", "disgust", "fear", "frustration", "contempt"}:
        return "negative"
    if "angry" in s or "anger" in s:
        return "negative"
    if s in {"positive", "negative", "neutral"}:
        return s
    return s


def map_model_label(label: str, model_id: str) -> str:
    s = str(label).strip().lower()
    mid = model_id.lower()
    if "wjl110/emotion-classifier" in mid or "emotion-classifier" in mid:
        if s == "label_0":
            return "positive"
        if s in {"label_1", "label_2"}:
            return "negative"
    if "johnson8187/chinese-emotion" in mid or "chinese-emotion" in mid:
        mapping = {
            "label_0": "neutral",   # 平淡语气
            "label_1": "drop",      # 关切语调
            "label_2": "positive",  # 开心语调
            "label_3": "negative",  # 愤怒语调
            "label_4": "negative",  # 悲伤语调
            "label_5": "drop",      # 疑问语调
            "label_6": "drop",      # 惊奇语调
            "label_7": "negative",  # 厌恶语调
        }
        return mapping.get(s, s)
    if "jd-full" in mid:
        if s in {"1", "label_0"} or s.startswith("star 1"):
            return "negative"
        if s in {"2", "label_1"} or s.startswith("star 2"):
            return "negative"
        if s in {"3", "label_2"} or s.startswith("star 3"):
            return "neutral"
        if s in {"4", "label_3"} or s.startswith("star 4"):
            return "positive"
        if s in {"5", "label_4"} or s.startswith("star 5"):
            return "positive"
    if s in {"positive", "pos", "label_1"} or s.startswith("positive "):
        return "positive"
    if s in {"negative", "neg", "label_0"} or s.startswith("negative "):
        return "negative"
    if s in {"neutral"}:
        return "neutral"
    return normalize_label(s)


def calc_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, Optional[float]]:
    if not y_true:
        return {"accuracy": None, "macro_f1": None, "weighted_f1": None}
    try:
        from sklearn.metrics import accuracy_score, f1_score
    except ImportError:
        return {"accuracy": None, "macro_f1": None, "weighted_f1": None}
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }


def benchmark_one_model(spec: ModelSpec, rows: List[Dict[str, str]], device: str) -> Dict[str, object]:
    t0 = time.perf_counter()
    load_error = ""
    tokenizer = None
    model = None
    id2label = {}
    param_count = None
    param_mb = None

    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(spec.model_id)
        model = AutoModelForSequenceClassification.from_pretrained(spec.model_id)
        model.to(device)
        model.eval()
        id2label = getattr(model.config, "id2label", {}) or {}
        param_count, param_mb = model_size(model)
    except Exception as e:
        load_error = f"load_failed: {e}"

    load_s = time.perf_counter() - t0
    details = []
    total_infer = 0.0
    y_true = []
    y_pred = []

    if not load_error:
        for i, r in enumerate(rows, start=1):
            text = r["text"]
            gt = normalize_label(r["label"]) if r["label"] else ""
            t1 = time.perf_counter()
            err = ""
            pred_raw = "unknown"
            score = 0.0
            try:
                inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                with torch.no_grad():
                    logits = model(**inputs).logits
                    probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
                idx = int(np.argmax(probs))
                score = float(probs[idx])
                pred_raw = str(id2label.get(idx, f"LABEL_{idx}"))
            except Exception as e:
                err = str(e)
                pred_raw = "error"
            infer_s = time.perf_counter() - t1
            total_infer += infer_s

            pred_norm = map_model_label(pred_raw, spec.model_id)
            if gt and pred_norm != "drop":
                y_true.append(gt)
                y_pred.append(pred_norm)

            details.append(
                {
                    "row_id": i,
                    "text": text,
                    "infer_seconds": round(infer_s, 6),
                    "pred_label_raw": pred_raw,
                    "pred_label_norm": pred_norm,
                    "pred_score": round(score, 6),
                    "gt_label_norm": gt,
                    "error": err,
                }
            )

    n = len(rows)
    metrics = calc_metrics(y_true, y_pred)
    return {
        "model_name": spec.name,
        "model_id": spec.model_id,
        "status": "ok" if not load_error else "failed",
        "error": load_error,
        "param_count": param_count,
        "param_memory_mb": None if param_mb is None else round(param_mb, 3),
        "load_seconds": round(load_s, 4),
        "num_texts": n,
        "total_infer_seconds": round(total_infer, 4),
        "avg_infer_seconds_per_text": round(total_infer / max(n, 1), 6),
        "texts_per_second": round(n / max(total_infer, 1e-6), 4),
        "accuracy": None if metrics["accuracy"] is None else round(metrics["accuracy"], 6),
        "macro_f1": None if metrics["macro_f1"] is None else round(metrics["macro_f1"], 6),
        "weighted_f1": None if metrics["weighted_f1"] is None else round(metrics["weighted_f1"], 6),
        "row_results": details,
    }


def write_summary_csv(results: List[Dict[str, object]], path: Path) -> None:
    fields = [
        "model_name",
        "model_id",
        "status",
        "error",
        "param_count",
        "param_memory_mb",
        "load_seconds",
        "num_texts",
        "total_infer_seconds",
        "avg_infer_seconds_per_text",
        "texts_per_second",
        "accuracy",
        "macro_f1",
        "weighted_f1",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in fields})


def main() -> None:
    parser = argparse.ArgumentParser("Benchmark multiple Chinese text emotion models.")
    parser.add_argument("--data", type=str, default="text/samples/test.csv")
    parser.add_argument("--text-col", type=str, default="text")
    parser.add_argument("--label-col", type=str, default="label")
    parser.add_argument("--models-json", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="experiments/text")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    rows = read_data(Path(args.data), args.text_col, args.label_col)
    models = parse_models(args.models_json)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for m in models:
        print(f"[Benchmark] {m.name} ({m.model_id}) ...")
        res = benchmark_one_model(m, rows, args.device)
        all_results.append(res)
        print(
            f"  status={res['status']}, texts/s={res['texts_per_second']}, "
            f"acc={res['accuracy']}, macro_f1={res['macro_f1']}"
        )

    summary_csv = out_dir / "text_benchmark_summary.csv"
    details_json = out_dir / "text_benchmark_details.json"
    write_summary_csv(all_results, summary_csv)
    details_json.write_text(
        json.dumps(
            {
                "data_path": str(Path(args.data).resolve()),
                "num_texts": len(rows),
                "results": all_results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved summary: {summary_csv.resolve()}")
    print(f"Saved details: {details_json.resolve()}")


if __name__ == "__main__":
    main()
