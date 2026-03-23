import argparse
import csv
import math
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


DEFAULT_LABEL_ORDER = ["ang", "sad", "neu", "hap", "fear", "disg", "surp"]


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


def build_label_mapping(rows: Sequence[Dict[str, str]]) -> Dict[str, int]:
    labels = sorted({r["label"] for r in rows}, key=lambda x: (DEFAULT_LABEL_ORDER.index(x) if x in DEFAULT_LABEL_ORDER else 999, x))
    return {label: idx for idx, label in enumerate(labels)}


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
        out = np.repeat(seq, target_len, axis=0)
        return out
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
        self.label2id = label2id
        self.feature_mode = feature_mode
        for r in rows:
            label = r["label"]
            if label not in label2id:
                continue
            self.items.append((r["seq_path"], label2id[label], r["utt_id"]))
        if not self.items:
            self.input_dim = 0
        else:
            sample = np.load(self.items[0][0])["keypoints"].astype(np.float32)
            sample = normalize_pose(sample)
            sample = build_features(sample, self.feature_mode)
            self.input_dim = int(sample.shape[1] * sample.shape[2])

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


def compute_class_weights(dataset: SkeletonEmotionDataset, num_classes: int) -> torch.Tensor:
    counts = np.zeros((num_classes,), dtype=np.float32)
    for _, y, _ in dataset.items:
        counts[y] += 1
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / counts
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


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


def run_epoch(model, loader, criterion, optimizer, device, num_classes: int):
    is_train = optimizer is not None
    model.train(is_train)
    losses: List[float] = []
    ys: List[int] = []
    ps: List[int] = []
    for x, y, _ in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        if is_train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        losses.append(float(loss.item()))
        pred = torch.argmax(logits, dim=1)
        ys.extend(y.detach().cpu().numpy().tolist())
        ps.extend(pred.detach().cpu().numpy().tolist())

    metrics = compute_metrics(np.array(ys), np.array(ps), n_cls=num_classes)
    metrics["loss"] = float(np.mean(losses)) if losses else math.nan
    return metrics


def parse_args():
    parser = argparse.ArgumentParser("Train baseline skeleton emotion model (BiLSTM)")
    parser.add_argument(
        "--manifest-csv",
        type=str,
        default="experiments/pose/session5_skeleton/skeleton_manifest.csv",
    )
    parser.add_argument("--out-dir", type=str, default="experiments/pose/session5_emotion_bilstm")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--feature-mode", type=str, default="joint", choices=["joint", "velocity", "joint+velocity"])
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--group-key", type=str, default="auto")
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    manifest_csv = Path(args.manifest_csv).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_manifest(manifest_csv)
    if len(rows) < 10:
        raise RuntimeError("Too few samples in manifest.")

    label2id = build_label_mapping(rows)
    rows = [r for r in rows if r["label"] in label2id]
    if len(label2id) < 2:
        raise RuntimeError("Need at least 2 classes to train.")

    train_rows, val_rows = split_by_group(rows, val_ratio=args.val_ratio, seed=args.seed, group_key=args.group_key)
    train_ds = SkeletonEmotionDataset(train_rows, seq_len=args.seq_len, label2id=label2id, feature_mode=args.feature_mode)
    val_ds = SkeletonEmotionDataset(val_rows, seq_len=args.seq_len, label2id=label2id, feature_mode=args.feature_mode)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("Empty train/val split. Try another val_ratio, seed, or group_key.")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    input_dim = train_ds.input_dim
    model = BiLSTMEmotion(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_classes=len(label2id),
        dropout=args.dropout,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    class_weights = compute_class_weights(train_ds, num_classes=len(label2id)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_uar = -1.0
    best_epoch = 0
    no_improve_epochs = 0
    history: List[Dict[str, float]] = []
    resolved_group_key = choose_group_key(rows, args.group_key)
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, optimizer, device, num_classes=len(label2id))
        va = run_epoch(model, val_loader, criterion, optimizer=None, device=device, num_classes=len(label2id))
        line = {
            "epoch": epoch,
            "train_loss": tr["loss"],
            "train_acc": tr["acc"],
            "train_macro_f1": tr["macro_f1"],
            "train_uar": tr["uar"],
            "val_loss": va["loss"],
            "val_acc": va["acc"],
            "val_macro_f1": va["macro_f1"],
            "val_uar": va["uar"],
        }
        history.append(line)
        print(
            "[E%03d] train loss=%.4f acc=%.4f f1=%.4f uar=%.4f | "
            "val loss=%.4f acc=%.4f f1=%.4f uar=%.4f"
            % (
                epoch,
                line["train_loss"],
                line["train_acc"],
                line["train_macro_f1"],
                line["train_uar"],
                line["val_loss"],
                line["val_acc"],
                line["val_macro_f1"],
                line["val_uar"],
            )
        )

        if line["val_uar"] > best_uar:
            best_uar = line["val_uar"]
            best_epoch = epoch
            no_improve_epochs = 0
            ckpt = {
                "model_state": model.state_dict(),
                "label2id": label2id,
                "seq_len": args.seq_len,
                "input_dim": input_dim,
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
                "weight_decay": args.weight_decay,
                "label_smoothing": args.label_smoothing,
                "feature_mode": args.feature_mode,
                "group_key": resolved_group_key,
                "best_epoch": best_epoch,
                "best_val_uar": best_uar,
            }
            torch.save(ckpt, out_dir / "best_model.pt")
        else:
            no_improve_epochs += 1

        if args.early_stop_patience > 0 and no_improve_epochs >= args.early_stop_patience:
            print(f"[EARLY_STOP] no improvement for {no_improve_epochs} epochs, best_epoch={best_epoch}")
            break

    history_csv = out_dir / "history.csv"
    with open(history_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    print(f"[DONE] labels={label2id}")
    print(f"[DONE] feature_mode={args.feature_mode}")
    print(f"[DONE] split_group={resolved_group_key}")
    print(f"[DONE] best_epoch={best_epoch}")
    print(f"[DONE] best_val_uar={best_uar:.4f}")
    print(f"[DONE] best model: {out_dir / 'best_model.pt'}")
    print(f"[DONE] history: {history_csv}")


if __name__ == "__main__":
    main()
