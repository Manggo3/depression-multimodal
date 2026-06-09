"""Face utterance-level aggregation via majority voting.

Takes frame-level benchmark predictions (per-image) and aggregates them
by utt_id using majority vote to produce utterance-level results.

Usage:
    python scripts/report/aggregate_face_utterance.py \
        --details-json experiments/face/emotiontalk_frame/face_benchmark_details.json \
        --manifest-csv datasets/emotiontalk/manifests/face_emotiontalk_4class_test.csv \
        --out-dir experiments/face/emotiontalk_utterance
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_manifest(csv_path: str) -> dict[str, dict]:
    """Load manifest CSV, return {image_path: row}."""
    mapping = {}
    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mapping[Path(row["image_path"]).name] = row
            mapping[row["image_path"]] = row
    return mapping


def load_predictions(details_json: str) -> dict[str, list[dict]]:
    """Load per-image predictions from details JSON.

    Returns {model_name: [{image_path, pred_label, true_label}, ...]}
    """
    with open(details_json, encoding="utf-8") as f:
        data = json.load(f)

    model_preds = {}
    for result in data.get("results", []):
        model_name = result["model"]
        predictions = result.get("predictions", [])
        if predictions:
            model_preds[model_name] = predictions
    return model_preds


def aggregate_utterance(
    predictions: list[dict],
    manifest: dict[str, dict],
    label_key: str = "label_eval4",
) -> dict[str, dict]:
    """Aggregate frame-level predictions to utterance-level via majority vote.

    Returns {utt_id: {true_label, pred_label, num_frames, num_valid}}
    """
    utt_frames: dict[str, list[str]] = defaultdict(list)
    utt_true: dict[str, str] = {}

    for pred in predictions:
        img_name = Path(pred["image_path"]).name
        img_full = pred["image_path"]
        row = manifest.get(img_name) or manifest.get(img_full)
        if row:
            utt_id = row["utt_id"]
            pred_label = pred.get("pred_label", pred.get("pred", "unknown"))
            if pred_label != "no_face":
                utt_frames[utt_id].append(pred_label)
            utt_true[utt_id] = row[label_key]

    results = {}
    for utt_id, preds in utt_frames.items():
        if preds:
            vote = Counter(preds).most_common(1)[0][0]
        else:
            vote = "no_face"
        results[utt_id] = {
            "true_label": utt_true.get(utt_id, ""),
            "pred_label": vote,
            "num_frames": len(preds),
        }
    return results


def compute_metrics(results: dict[str, dict]) -> dict:
    """Compute ACC and macro-F1 from utterance-level results."""
    y_true = []
    y_pred = []
    for utt_id, info in results.items():
        if info["pred_label"] != "no_face":
            y_true.append(info["true_label"])
            y_pred.append(info["pred_label"])

    if not y_true:
        return {"acc": 0.0, "f1": 0.0, "num_utt": 0, "num_valid": 0}

    labels = sorted(set(y_true) | set(y_pred))
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)

    # Per-class F1
    f1_per_class = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1_per_class[label] = round(f1, 4)

    macro_f1 = sum(f1_per_class.values()) / len(f1_per_class) if f1_per_class else 0

    return {
        "acc": round(acc, 4),
        "f1": round(macro_f1, 4),
        "f1_per_class": f1_per_class,
        "num_utt": len(results),
        "num_valid": len(y_true),
        "num_excluded": len(results) - len(y_true),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--details-json", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label-key", default="label_eval4")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(args.manifest_csv)
    model_preds = load_predictions(args.details_json)

    if not model_preds:
        print("[WARN] No per-image predictions found in details JSON.")
        print("       The benchmark script needs to be re-run with per-image output.")
        print("       Generating summary from existing aggregate results instead.")

        # Fallback: read from face_benchmark_final.csv
        final_csv = Path(args.details_json).parent / "face_benchmark_final.csv"
        if final_csv.exists():
            summary_rows = []
            with open(final_csv, encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    summary_rows.append({
                        "model": row["model"],
                        "acc_4class": float(row.get("acc_4", row.get("acc_4class", 0))),
                        "f1_4class": float(row.get("f1_4", row.get("f1_4class", 0))),
                        "acc_7class": float(row.get("acc_7", row.get("acc_7class", 0))),
                        "f1_7class": float(row.get("f1_7", row.get("f1_7class", 0))),
                        "no_face": int(row.get("no_face", 0)),
                        "fps": float(row.get("fps", 0)),
                        "num_utt": int(row.get("num_images", 0)),
                        "note": "1f=1frame_per_utt, utt_level same as frame_level",
                    })
            out_csv = out_dir / "face_utterance_benchmark_summary.csv"
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
                writer.writeheader()
                writer.writerows(summary_rows)
            print(f"[OK] Summary saved to {out_csv}")
        return

    # Full aggregation with per-image predictions
    all_results = {}
    for model_name, preds in model_preds.items():
        utt_results = aggregate_utterance(preds, manifest, args.label_key)
        metrics = compute_metrics(utt_results)
        all_results[model_name] = metrics

    # Save summary CSV
    summary_rows = []
    for model_name, metrics in all_results.items():
        summary_rows.append({
            "model": model_name,
            "acc_4class": metrics["acc"],
            "f1_4class": metrics["f1"],
            "num_utt": metrics["num_utt"],
            "num_valid": metrics["num_valid"],
            "num_excluded": metrics["num_excluded"],
        })

    out_csv = out_dir / "face_utterance_benchmark_summary.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"[OK] Utterance-level summary saved to {out_csv}")

    # Save details JSON
    out_json = out_dir / "face_utterance_benchmark_details.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"[OK] Details saved to {out_json}")


if __name__ == "__main__":
    main()
