import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def load_predictions(path: Path) -> Tuple[Dict[str, Dict[str, str]], List[str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No prediction rows found in: {path}")
    conf_cols = [c for c in rows[0].keys() if c.startswith("conf_")]
    if not conf_cols:
        raise RuntimeError(f"No confidence columns found in: {path}")
    by_utt = {row["utt_id"]: row for row in rows}
    return by_utt, conf_cols


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int) -> np.ndarray:
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int) -> Dict[str, float]:
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    f1_list = []
    recall_list = []
    for c in range(n_cls):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_list.append(float(f1))
        recall_list.append(float(recall))
    return {"acc": acc, "macro_f1": float(np.mean(f1_list)), "uar": float(np.mean(recall_list))}


def per_class_stats(cm: np.ndarray, labels: List[str]) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for c, label in enumerate(labels):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        support = int(cm[c, :].sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        rows.append({"label": label, "support": support, "precision": precision, "recall": recall, "f1": f1})
    return rows


def save_confusion_csv(cm: np.ndarray, out_csv: Path, labels: List[str]):
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred"] + labels)
        for i, row in enumerate(cm):
            writer.writerow([labels[i]] + row.tolist())


def save_confusion_norm_csv(cm: np.ndarray, out_csv: Path, labels: List[str]):
    cmf = cm.astype(np.float64)
    row_sum = cmf.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    norm = cmf / row_sum
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred"] + labels)
        for i, row in enumerate(norm):
            writer.writerow([labels[i]] + [f"{x:.6f}" for x in row.tolist()])


def parse_args():
    parser = argparse.ArgumentParser("Fuse two pose prediction csv files by averaging probabilities")
    parser.add_argument("--pred-a", type=str, required=True)
    parser.add_argument("--pred-b", type=str, required=True)
    parser.add_argument("--weight-a", type=float, default=0.5)
    parser.add_argument("--weight-b", type=float, default=0.5)
    parser.add_argument("--out-dir", type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    pred_a, conf_cols_a = load_predictions(Path(args.pred_a).expanduser().resolve())
    pred_b, conf_cols_b = load_predictions(Path(args.pred_b).expanduser().resolve())
    if conf_cols_a != conf_cols_b:
        raise RuntimeError(f"Confidence columns differ: {conf_cols_a} vs {conf_cols_b}")

    labels = [c.replace("conf_", "", 1) for c in conf_cols_a]
    label2id = {label: idx for idx, label in enumerate(labels)}
    shared_utts = sorted(set(pred_a.keys()) & set(pred_b.keys()))
    if not shared_utts:
        raise RuntimeError("No overlapping utt_id entries between the two prediction files.")

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    total_w = args.weight_a + args.weight_b
    if total_w <= 0:
        raise RuntimeError("The sum of weights must be positive.")

    rows_out: List[Dict[str, str]] = []
    y_true: List[int] = []
    y_pred: List[int] = []
    for utt_id in shared_utts:
        row_a = pred_a[utt_id]
        row_b = pred_b[utt_id]
        true_label = row_a["true_label"]
        if row_b["true_label"] != true_label:
            raise RuntimeError(f"Mismatched true label for utt_id={utt_id}: {true_label} vs {row_b['true_label']}")
        probs_a = np.array([float(row_a[c]) for c in conf_cols_a], dtype=np.float32)
        probs_b = np.array([float(row_b[c]) for c in conf_cols_b], dtype=np.float32)
        probs = (args.weight_a * probs_a + args.weight_b * probs_b) / total_w
        pred_idx = int(np.argmax(probs))
        pred_label = labels[pred_idx]
        y_true.append(label2id[true_label])
        y_pred.append(pred_idx)
        row = {"utt_id": utt_id, "true_label": true_label, "pred_label": pred_label}
        for idx, col in enumerate(conf_cols_a):
            row[col] = f"{probs[idx]:.6f}"
        rows_out.append(row)

    y_true_np = np.array(y_true, dtype=np.int64)
    y_pred_np = np.array(y_pred, dtype=np.int64)
    cm = confusion_matrix(y_true_np, y_pred_np, len(labels))
    metrics = compute_metrics(y_true_np, y_pred_np, len(labels))

    with open(out_dir / "metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["num_samples", "acc", "macro_f1", "uar", "weight_a", "weight_b"])
        writer.writeheader()
        writer.writerow(
            {
                "num_samples": len(shared_utts),
                "acc": f"{metrics['acc']:.6f}",
                "macro_f1": f"{metrics['macro_f1']:.6f}",
                "uar": f"{metrics['uar']:.6f}",
                "weight_a": f"{args.weight_a:.4f}",
                "weight_b": f"{args.weight_b:.4f}",
            }
        )

    with open(out_dir / "per_class_metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "support", "precision", "recall", "f1"])
        writer.writeheader()
        writer.writerows(per_class_stats(cm, labels))

    with open(out_dir / "predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["utt_id", "true_label", "pred_label"] + conf_cols_a)
        writer.writeheader()
        writer.writerows(rows_out)

    save_confusion_csv(cm, out_dir / "confusion_matrix.csv", labels)
    save_confusion_norm_csv(cm, out_dir / "confusion_matrix_norm.csv", labels)

    print(
        "[DONE] samples=%d acc=%.4f macro_f1=%.4f uar=%.4f"
        % (len(shared_utts), metrics["acc"], metrics["macro_f1"], metrics["uar"])
    )
    print(f"[DONE] out_dir={out_dir}")


if __name__ == "__main__":
    main()
