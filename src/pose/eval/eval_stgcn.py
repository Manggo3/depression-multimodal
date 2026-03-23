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
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def choose_group_key(rows: Sequence[Dict[str, str]], group_key: str) -> str:
    if group_key != "auto":
        return group_key
    for key in ("group_id", "actor", "dialog", "speaker", "scene_id"):
        if any((r.get(key) or "").strip() for r in rows):
            return key
    return "utt_id"


def split_by_group(rows: Sequence[Dict[str, str]], val_ratio: float, seed: int, group_key: str) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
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
    root = (xyz[:, 23:24, :] + xyz[:, 24:25, :]) * 0.5 if xyz.shape[1] > 24 else xyz[:, 0:1, :]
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


class SkeletonEmotionDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, str]], seq_len: int, label2id: Dict[str, int]):
        self.items: List[Tuple[str, int, str]] = []
        self.seq_len = seq_len
        for r in rows:
            if r["label"] in label2id:
                self.items.append((r["seq_path"], label2id[r["label"]], r["utt_id"]))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        seq_path, y, utt_id = self.items[idx]
        arr = normalize_pose(np.load(seq_path)["keypoints"].astype(np.float32))
        arr = temporal_resize(arr, self.seq_len)
        arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(arr), torch.tensor(y, dtype=torch.long), utt_id


def build_adjacency(num_joints: int, edges: Sequence[Tuple[int, int]]) -> torch.Tensor:
    a_self = np.eye(num_joints, dtype=np.float32)
    a_neigh = np.zeros((num_joints, num_joints), dtype=np.float32)
    for i, j in edges:
        a_neigh[i, j] = 1.0
        a_neigh[j, i] = 1.0
    deg = np.sum(a_neigh, axis=1, keepdims=True)
    deg[deg == 0] = 1.0
    a_neigh = a_neigh / deg
    return torch.tensor(np.stack([a_self, a_neigh], axis=0), dtype=torch.float32)


class GraphConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_subsets: int):
        super().__init__()
        self.num_subsets = num_subsets
        self.proj = nn.Conv2d(in_channels * num_subsets, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        xs = [torch.einsum("nctv,vw->nctw", x, a[k]) for k in range(self.num_subsets)]
        return self.proj(torch.cat(xs, dim=1))


class STGCNBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, dropout: float, num_subsets: int):
        super().__init__()
        self.gcn = GraphConv(in_channels, out_channels, num_subsets)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=(9, 1), stride=(stride, 1), padding=(4, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout),
        )
        self.residual = nn.Identity() if in_channels == out_channels and stride == 1 else nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
            nn.BatchNorm2d(out_channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.relu(self.tcn(self.gcn(x, a)) + self.residual(x))


class STGCNEmotion(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, dropout: float, num_joints: int, adjacency: torch.Tensor):
        super().__init__()
        self.register_buffer("a", adjacency)
        self.data_bn = nn.BatchNorm1d(in_channels * num_joints)
        k = self.a.shape[0]
        self.block1 = STGCNBlock(in_channels, 64, 1, dropout, k)
        self.block2 = STGCNBlock(64, 64, 1, dropout, k)
        self.block3 = STGCNBlock(64, 128, 2, dropout, k)
        self.block4 = STGCNBlock(128, 128, 1, dropout, k)
        self.block5 = STGCNBlock(128, 256, 2, dropout, k)
        self.block6 = STGCNBlock(256, 256, 1, dropout, k)
        self.head = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, t, v = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(n, v * c, t)
        x = self.data_bn(x)
        x = x.view(n, v, c, t).permute(0, 2, 3, 1).contiguous()
        x = self.block1(x, self.a)
        x = self.block2(x, self.a)
        x = self.block3(x, self.a)
        x = self.block4(x, self.a)
        x = self.block5(x, self.a)
        x = self.block6(x, self.a)
        return self.head(x.mean(dim=-1).mean(dim=-1))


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
        rows.append({"label": id2label[c], "support": support, "precision": precision, "recall": recall, "f1": f1})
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
    parser = argparse.ArgumentParser("Evaluate ST-GCN model and export confusion matrix")
    parser.add_argument("--manifest-csv", type=str, default="experiments/pose/session5_skeleton/skeleton_manifest.csv")
    parser.add_argument("--checkpoint", type=str, default="experiments/pose/session5_emotion_stgcn_tuned/best_model.pt")
    parser.add_argument("--out-dir", type=str, default="experiments/pose/session5_emotion_stgcn_tuned/eval")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "all"])
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--group-key", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    rows = load_manifest(Path(args.manifest_csv).expanduser().resolve())
    ckpt = torch.load(Path(args.checkpoint).expanduser().resolve(), map_location="cpu")
    label2id = {str(k): int(v) for k, v in ckpt["label2id"].items()}
    id2label = {v: k for k, v in label2id.items()}
    rows = [r for r in rows if r["label"] in label2id]
    group_key = ckpt.get("group_key", args.group_key)
    tr_rows, va_rows = split_by_group(rows, args.val_ratio, args.seed, group_key)
    eval_rows = tr_rows if args.split == "train" else va_rows if args.split == "val" else rows
    if len(eval_rows) == 0:
        raise RuntimeError("Empty evaluation set.")
    seq_len = int(ckpt["seq_len"])
    in_channels = int(ckpt["in_channels"])
    num_joints = int(ckpt["num_joints"])
    adjacency = build_adjacency(num_joints, [tuple(edge) for edge in ckpt["edges"]])
    model = STGCNEmotion(in_channels, len(label2id), float(ckpt.get("dropout", 0.3)), num_joints, adjacency)
    model.load_state_dict(ckpt["model_state"])
    ds = SkeletonEmotionDataset(eval_rows, seq_len, label2id)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    confidence_columns = [f"conf_{id2label[i]}" for i in range(len(label2id))]
    y_true: List[int] = []
    y_pred: List[int] = []
    pred_rows: List[Dict[str, str]] = []
    with torch.no_grad():
        for x, y, utt_ids in dl:
            probs = torch.softmax(model(x.to(device)), dim=1)
            pred = torch.argmax(probs, dim=1).detach().cpu().numpy()
            prob_np = probs.detach().cpu().numpy()
            y_np = y.detach().cpu().numpy()
            for i in range(len(utt_ids)):
                yt = int(y_np[i])
                yp = int(pred[i])
                y_true.append(yt)
                y_pred.append(yp)
                row = {"utt_id": str(utt_ids[i]), "true_label": id2label[yt], "pred_label": id2label[yp]}
                for cls_idx in range(len(label2id)):
                    row[f"conf_{id2label[cls_idx]}"] = f"{prob_np[i, cls_idx]:.6f}"
                pred_rows.append(row)
    y_true_np = np.array(y_true, dtype=np.int64)
    y_pred_np = np.array(y_pred, dtype=np.int64)
    cm = confusion_matrix(y_true_np, y_pred_np, len(label2id))
    metrics = compute_metrics(y_true_np, y_pred_np, len(label2id))
    with open(out_dir / "metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "num_samples", "acc", "macro_f1", "uar"])
        writer.writeheader()
        writer.writerow({"split": args.split, "num_samples": len(y_true), "acc": f"{metrics['acc']:.6f}", "macro_f1": f"{metrics['macro_f1']:.6f}", "uar": f"{metrics['uar']:.6f}"})
    with open(out_dir / "per_class_metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "support", "precision", "recall", "f1"])
        writer.writeheader()
        writer.writerows(per_class_stats(cm, id2label))
    with open(out_dir / "predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["utt_id", "true_label", "pred_label"] + confidence_columns)
        writer.writeheader()
        writer.writerows(pred_rows)
    save_confusion_csv(cm, out_dir / "confusion_matrix.csv", id2label)
    save_confusion_norm_csv(cm, out_dir / "confusion_matrix_norm.csv", id2label)
    print("[DONE] split=%s samples=%d acc=%.4f macro_f1=%.4f uar=%.4f" % (args.split, len(y_true), metrics["acc"], metrics["macro_f1"], metrics["uar"]))
    print(f"[DONE] group_key={group_key}")
    print(f"[DONE] out_dir={out_dir}")


if __name__ == "__main__":
    main()
