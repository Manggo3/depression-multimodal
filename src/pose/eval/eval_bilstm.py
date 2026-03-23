import argparse
import csv
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except ImportError as e:
    raise RuntimeError("Please install pytorch first: pip install torch") from e


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_manifest(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def choose_group_key(rows: Sequence[Dict[str, str]], group_key: str) -> str:
    if group_key != "auto":
        return group_key
    for key in ("group_id", "actor", "dialog", "speaker", "scene_id"):
        if any((r.get(key) or "").strip() for r in rows):
            return key
    return "utt_id"


def split_by_group(
    rows: Sequence[Dict[str, str]],
    val_ratio: float,
    seed: int,
    group_key: str,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    resolved_group_key = choose_group_key(rows, group_key)
    groups = sorted({(r.get(resolved_group_key) or "").strip() or r["utt_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * val_ratio)))
    val_groups = set(groups[:n_val])
    train_rows = [r for r in rows if ((r.get(resolved_group_key) or "").strip() or r["utt_id"]) not in val_groups]
    val_rows = [r for r in rows if ((r.get(resolved_group_key) or "").strip() or r["utt_id"]) in val_groups]
    return train_rows, val_rows


def normalize_pose(seq: np.ndarray) -> np.ndarray:
    xyz = seq[:, :, :3].astype(np.float32)
    vis = seq[:, :, 3:4].astype(np.float32)

    if xyz.shape[1] > 24:
        root = (xyz[:, 23:24, :] + xyz[:, 24:25, :]) * 0.5
    else:
        root = xyz[:, 0:1, :]
    xyz = xyz - root

    scale = np.linalg.norm(xyz, axis=2, keepdims=False).mean(axis=1, keepdims=True)
    scale = np.maximum(scale, 1e-4).reshape(-1, 1, 1)
    xyz = xyz / scale
    return np.concatenate([xyz, vis], axis=2)


def temporal_resize(seq: np.ndarray, target_len: int) -> np.ndarray:
    t = seq.shape[0]
    if t == target_len:
        return seq
    if t <= 1:
        return np.repeat(seq, target_len, axis=0)
    old_idx = np.linspace(0.0, 1.0, num=t, dtype=np.float32)
    new_idx = np.linspace(0.0, 1.0, num=target_len, dtype=np.float32)
    out = np.zeros((target_len, seq.shape[1], seq.shape[2]), dtype=np.float32)
    for j in range(seq.shape[1]):
        for k in range(seq.shape[2]):
            out[:, j, k] = np.interp(new_idx, old_idx, seq[:, j, k])
    return out


def build_features(seq: np.ndarray, feature_mode: str) -> np.ndarray:
    if feature_mode == "joint":
        return seq
    vel = np.zeros_like(seq, dtype=np.float32)
    if seq.shape[0] > 1:
        vel[1:] = seq[1:] - seq[:-1]
    if feature_mode == "velocity":
        return vel
    if feature_mode == "joint+velocity":
        return np.concatenate([seq, vel], axis=2)
    raise ValueError(f"Unknown feature_mode: {feature_mode}")


class SkeletonEmotionDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, str]], seq_len: int, label2id: Dict[str, int], feature_mode: str):
        self.items: List[Tuple[str, int, str]] = []
        self.seq_len = seq_len
        self.feature_mode = feature_mode
        for r in rows:
            label = r["label"]
            if label not in label2id:
                continue
            self.items.append((r["seq_path"], label2id[label], r["utt_id"]))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        seq_path, y, utt_id = self.items[idx]
        arr = np.load(seq_path)["keypoints"].astype(np.float32)
        arr = normalize_pose(arr)
        arr = build_features(arr, self.feature_mode)
        arr = temporal_resize(arr, self.seq_len)
        arr = arr.reshape(self.seq_len, -1)
        x = torch.from_numpy(arr)
        y_t = torch.tensor(y, dtype=torch.long)
        return x, y_t, utt_id


class BiLSTMEmotion(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, num_classes: int, dropout: float):
        super().__init__()
        self.rnn = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        pooled = out.mean(dim=1)
        logits = self.head(pooled)
        return logits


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
        denom_p = tp + fp
        denom_r = tp + fn
        precision = tp / denom_p if denom_p > 0 else 0.0
        recall = tp / denom_r if denom_r > 0 else 0.0
        if precision + recall > 0:
            f1 = 2.0 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
        f1_list.append(float(f1))
        recall_list.append(float(recall))
    return {
        "acc": acc,
        "macro_f1": float(np.mean(f1_list)),
        "uar": float(np.mean(recall_list)),
    }


def per_class_stats(cm: np.ndarray, id2label: Dict[int, str]) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for c in range(cm.shape[0]):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        support = int(cm[c, :].sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        rows.append(
            {
                "label": id2label[c],
                "support": support,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return rows


def save_confusion_csv(cm: np.ndarray, out_csv: Path, id2label: Dict[int, str]):
    labels = [id2label[i] for i in range(cm.shape[0])]
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred"] + labels)
        for i, row in enumerate(cm):
            writer.writerow([labels[i]] + row.tolist())


def save_confusion_norm_csv(cm: np.ndarray, out_csv: Path, id2label: Dict[int, str]):
    labels = [id2label[i] for i in range(cm.shape[0])]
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
    parser = argparse.ArgumentParser("Evaluate BiLSTM emotion model and export confusion matrix")
    parser.add_argument(
        "--manifest-csv",
        type=str,
        default="experiments/pose/session5_skeleton/skeleton_manifest.csv",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="experiments/pose/session5_emotion_bilstm/best_model.pt",
    )
    parser.add_argument("--out-dir", type=str, default="experiments/pose/session5_emotion_bilstm/eval")
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "train", "all"],
        help="Evaluate on train/val/all split based on the training grouping.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--group-key", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    manifest_csv = Path(args.manifest_csv).expanduser().resolve()
    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_manifest(manifest_csv)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    label2id = {str(k): int(v) for k, v in ckpt["label2id"].items()}
    id2label = {v: k for k, v in label2id.items()}
    rows = [r for r in rows if r["label"] in label2id]

    group_key = ckpt.get("group_key", args.group_key)
    tr_rows, va_rows = split_by_group(rows, val_ratio=args.val_ratio, seed=args.seed, group_key=group_key)
    if args.split == "train":
        eval_rows = tr_rows
    elif args.split == "val":
        eval_rows = va_rows
    else:
        eval_rows = rows

    if len(eval_rows) == 0:
        raise RuntimeError("Empty evaluation set.")

    seq_len = int(ckpt["seq_len"])
    input_dim = int(ckpt["input_dim"])
    hidden_dim = int(ckpt["hidden_dim"])
    num_layers = int(ckpt["num_layers"])
    dropout = float(ckpt["dropout"])

    feature_mode = str(ckpt.get("feature_mode", "joint"))
    ds = SkeletonEmotionDataset(eval_rows, seq_len=seq_len, label2id=label2id, feature_mode=feature_mode)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = BiLSTMEmotion(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_classes=len(label2id),
        dropout=dropout,
    )
    model.load_state_dict(ckpt["model_state"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    confidence_columns = [f"conf_{id2label[i]}" for i in range(len(label2id))]
    y_true: List[int] = []
    y_pred: List[int] = []
    pred_rows: List[Dict[str, str]] = []
    with torch.no_grad():
        for x, y, utt_ids in dl:
            x = x.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1).detach().cpu().numpy()
            prob_np = probs.detach().cpu().numpy()
            y_np = y.detach().cpu().numpy()
            for i in range(len(utt_ids)):
                yt = int(y_np[i])
                yp = int(pred[i])
                y_true.append(yt)
                y_pred.append(yp)
                row = {
                    "utt_id": str(utt_ids[i]),
                    "true_label": id2label[yt],
                    "pred_label": id2label[yp],
                }
                for cls_idx in range(len(label2id)):
                    row[f"conf_{id2label[cls_idx]}"] = f"{prob_np[i, cls_idx]:.6f}"
                pred_rows.append(row)

    y_true_np = np.array(y_true, dtype=np.int64)
    y_pred_np = np.array(y_pred, dtype=np.int64)
    cm = confusion_matrix(y_true_np, y_pred_np, len(label2id))
    metrics = compute_metrics(y_true_np, y_pred_np, len(label2id))
    cls_stats = per_class_stats(cm, id2label=id2label)

    with open(out_dir / "metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "num_samples", "acc", "macro_f1", "uar"])
        writer.writeheader()
        writer.writerow(
            {
                "split": args.split,
                "num_samples": len(y_true),
                "acc": f"{metrics['acc']:.6f}",
                "macro_f1": f"{metrics['macro_f1']:.6f}",
                "uar": f"{metrics['uar']:.6f}",
            }
        )

    with open(out_dir / "per_class_metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "support", "precision", "recall", "f1"])
        writer.writeheader()
        writer.writerows(cls_stats)

    with open(out_dir / "predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["utt_id", "true_label", "pred_label"] + confidence_columns,
        )
        writer.writeheader()
        writer.writerows(pred_rows)

    save_confusion_csv(cm, out_dir / "confusion_matrix.csv", id2label=id2label)
    save_confusion_norm_csv(cm, out_dir / "confusion_matrix_norm.csv", id2label=id2label)

    print(
        "[DONE] split=%s samples=%d acc=%.4f macro_f1=%.4f uar=%.4f"
        % (args.split, len(y_true), metrics["acc"], metrics["macro_f1"], metrics["uar"])
    )
    print(f"[DONE] group_key={group_key}")
    print(f"[DONE] out_dir={out_dir}")


if __name__ == "__main__":
    main()
