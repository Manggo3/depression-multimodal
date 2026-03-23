import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError as e:
    raise RuntimeError("Please install pytorch first: pip install torch") from e


def load_predictions(path: Path) -> Tuple[Dict[str, Dict[str, str]], List[str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No prediction rows found in: {path}")
    conf_cols = [c for c in rows[0].keys() if c.startswith("conf_")]
    if not conf_cols:
        raise RuntimeError(f"No confidence columns found in: {path}")
    return {row["utt_id"]: row for row in rows}, conf_cols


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


class StackingMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def parse_args():
    parser = argparse.ArgumentParser("Train a small stacking model on train predictions and evaluate on eval predictions")
    parser.add_argument("--pred-a", type=str, default="")
    parser.add_argument("--pred-b", type=str, default="")
    parser.add_argument("--train-pred-a", type=str, default="")
    parser.add_argument("--train-pred-b", type=str, default="")
    parser.add_argument("--eval-pred-a", type=str, default="")
    parser.add_argument("--eval-pred-b", type=str, default="")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_xy(pred_a: Dict[str, Dict[str, str]], pred_b: Dict[str, Dict[str, str]], conf_cols: List[str], label2id: Dict[str, int]) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
    shared_utts = sorted(set(pred_a.keys()) & set(pred_b.keys()))
    if not shared_utts:
        raise RuntimeError("No overlapping utt_id entries between prediction files.")
    feats: List[np.ndarray] = []
    ys: List[int] = []
    for utt_id in shared_utts:
        row_a = pred_a[utt_id]
        row_b = pred_b[utt_id]
        true_label = row_a["true_label"]
        if row_b["true_label"] != true_label:
            raise RuntimeError(f"Mismatched true label for utt_id={utt_id}: {true_label} vs {row_b['true_label']}")
        probs_a = np.array([float(row_a[c]) for c in conf_cols], dtype=np.float32)
        probs_b = np.array([float(row_b[c]) for c in conf_cols], dtype=np.float32)
        feats.append(np.concatenate([probs_a, probs_b], axis=0))
        ys.append(label2id[true_label])
    x = torch.tensor(np.stack(feats, axis=0), dtype=torch.float32)
    y = torch.tensor(np.array(ys, dtype=np.int64), dtype=torch.long)
    return shared_utts, x, y


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_pred_a_path = args.train_pred_a or args.pred_a
    train_pred_b_path = args.train_pred_b or args.pred_b
    eval_pred_a_path = args.eval_pred_a or train_pred_a_path
    eval_pred_b_path = args.eval_pred_b or train_pred_b_path
    if not train_pred_a_path or not train_pred_b_path:
        raise RuntimeError("Provide either --pred-a/--pred-b or explicit train/eval prediction files.")

    pred_a_train, conf_cols_train = load_predictions(Path(train_pred_a_path).expanduser().resolve())
    pred_b_train, conf_cols_train_b = load_predictions(Path(train_pred_b_path).expanduser().resolve())
    pred_a_eval, conf_cols_eval = load_predictions(Path(eval_pred_a_path).expanduser().resolve())
    pred_b_eval, conf_cols_eval_b = load_predictions(Path(eval_pred_b_path).expanduser().resolve())
    if conf_cols_train != conf_cols_train_b or conf_cols_train != conf_cols_eval or conf_cols_train != conf_cols_eval_b:
        raise RuntimeError("Confidence columns differ across prediction files.")

    labels = [c.replace("conf_", "", 1) for c in conf_cols_train]
    label2id = {label: idx for idx, label in enumerate(labels)}
    train_utts, x_train, y_train = build_xy(pred_a_train, pred_b_train, conf_cols_train, label2id)
    eval_utts, x_eval, y_eval = build_xy(pred_a_eval, pred_b_eval, conf_cols_train, label2id)

    model = StackingMLP(input_dim=x_train.shape[1], num_classes=len(labels), hidden_dim=args.hidden_dim, dropout=args.dropout)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = None
    best_uar = -1.0
    for _ in range(args.epochs):
        model.train()
        loss = criterion(model(x_train), y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_eval = torch.argmax(model(x_eval), dim=1).cpu().numpy()
        metrics = compute_metrics(y_eval.cpu().numpy(), pred_eval, len(labels))
        if metrics["uar"] > best_uar:
            best_uar = metrics["uar"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Failed to train stacking model.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x_eval), dim=1).cpu().numpy()
    pred = np.argmax(probs, axis=1)

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_eval.cpu().numpy(), pred, len(labels))
    metrics = compute_metrics(y_eval.cpu().numpy(), pred, len(labels))

    rows_out: List[Dict[str, str]] = []
    for idx, utt_id in enumerate(eval_utts):
        row = {"utt_id": utt_id, "true_label": labels[int(y_eval[idx].item())], "pred_label": labels[int(pred[idx])]}
        for cls_idx, label in enumerate(labels):
            row[f"conf_{label}"] = f"{probs[idx, cls_idx]:.6f}"
        rows_out.append(row)

    with open(out_dir / "metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["num_samples", "num_train_samples", "num_eval_samples", "acc", "macro_f1", "uar", "hidden_dim", "dropout", "lr"])
        writer.writeheader()
        writer.writerow(
            {
                "num_samples": len(eval_utts),
                "num_train_samples": len(train_utts),
                "num_eval_samples": len(eval_utts),
                "acc": f"{metrics['acc']:.6f}",
                "macro_f1": f"{metrics['macro_f1']:.6f}",
                "uar": f"{metrics['uar']:.6f}",
                "hidden_dim": args.hidden_dim,
                "dropout": f"{args.dropout:.4f}",
                "lr": f"{args.lr:.6f}",
            }
        )

    with open(out_dir / "per_class_metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "support", "precision", "recall", "f1"])
        writer.writeheader()
        writer.writerows(per_class_stats(cm, labels))

    with open(out_dir / "predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["utt_id", "true_label", "pred_label"] + conf_cols_train)
        writer.writeheader()
        writer.writerows(rows_out)

    torch.save(
        {
            "model_state": model.state_dict(),
            "labels": labels,
            "conf_cols": conf_cols_train,
            "input_dim": int(x_train.shape[1]),
            "hidden_dim": int(args.hidden_dim),
            "dropout": float(args.dropout),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "label_smoothing": float(args.label_smoothing),
            "train_pred_a": str(Path(train_pred_a_path).expanduser().resolve()),
            "train_pred_b": str(Path(train_pred_b_path).expanduser().resolve()),
            "eval_pred_a": str(Path(eval_pred_a_path).expanduser().resolve()),
            "eval_pred_b": str(Path(eval_pred_b_path).expanduser().resolve()),
            "num_train_samples": int(len(train_utts)),
            "num_eval_samples": int(len(eval_utts)),
        },
        out_dir / "stacking_model.pt",
    )

    save_confusion_csv(cm, out_dir / "confusion_matrix.csv", labels)
    save_confusion_norm_csv(cm, out_dir / "confusion_matrix_norm.csv", labels)

    print("[DONE] samples=%d acc=%.4f macro_f1=%.4f uar=%.4f" % (len(eval_utts), metrics["acc"], metrics["macro_f1"], metrics["uar"]))
    print(f"[DONE] out_dir={out_dir}")


if __name__ == "__main__":
    main()
