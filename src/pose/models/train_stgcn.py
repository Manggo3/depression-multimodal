import argparse
import csv
import json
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
MP_POSE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_manifest(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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
        if self.items:
            sample = normalize_pose(np.load(self.items[0][0])["keypoints"].astype(np.float32))
            self.num_joints = int(sample.shape[1])
            self.in_channels = int(sample.shape[2])
        else:
            self.num_joints = 0
            self.in_channels = 0

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        seq_path, y, utt_id = self.items[idx]
        arr = normalize_pose(np.load(seq_path)["keypoints"].astype(np.float32))
        arr = temporal_resize(arr, self.seq_len)
        arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(arr), torch.tensor(y, dtype=torch.long), utt_id


def extract_bvh_edges(source_path: Path) -> List[Tuple[int, int]]:
    if not source_path.exists():
        return []
    lines = source_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    parents: List[int] = []
    stack: List[int] = []
    current_joint = None
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("MOTION"):
            break
        if line.startswith("ROOT ") or line.startswith("JOINT "):
            parents.append(stack[-1] if stack else -1)
            current_joint = len(parents) - 1
            i += 1
            continue
        if line.startswith("End Site"):
            current_joint = None
            i += 1
            continue
        if line == "{":
            if current_joint is not None:
                stack.append(current_joint)
            i += 1
            continue
        if line == "}":
            if stack:
                stack.pop()
            current_joint = stack[-1] if stack else None
            i += 1
            continue
        i += 1
    return [(child, parent) for child, parent in enumerate(parents) if parent >= 0]


def load_subset_edges(manifest_dir: Path, num_joints: int) -> List[Tuple[int, int]]:
    spec_path = manifest_dir / "subset_spec.json"
    if not spec_path.exists():
        return []
    try:
        payload = json.loads(spec_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    spec_num_joints = int(payload.get("num_joints", -1))
    if spec_num_joints != num_joints:
        return []
    edges = payload.get("edges", [])
    parsed: List[Tuple[int, int]] = []
    for edge in edges:
        if isinstance(edge, (list, tuple)) and len(edge) == 2:
            parsed.append((int(edge[0]), int(edge[1])))
    return parsed


def resolve_edges(rows: Sequence[Dict[str, str]], num_joints: int, manifest_dir: Path) -> List[Tuple[int, int]]:
    if num_joints == 33:
        return MP_POSE_EDGES
    subset_edges = load_subset_edges(manifest_dir, num_joints)
    if subset_edges:
        return subset_edges
    for row in rows:
        edges = extract_bvh_edges(Path(row.get("source_path", "")))
        if edges:
            return [(i, j) for i, j in edges if 0 <= i < num_joints and 0 <= j < num_joints]
    return [(i - 1, i) for i in range(1, num_joints)]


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


def compute_class_weights(dataset: SkeletonEmotionDataset, num_classes: int) -> torch.Tensor:
    counts = np.zeros((num_classes,), dtype=np.float32)
    for _, y, _ in dataset.items:
        counts[y] += 1
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / counts
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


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
    parser = argparse.ArgumentParser("Train ST-GCN baseline for skeleton emotion recognition")
    parser.add_argument("--manifest-csv", type=str, default="experiments/pose/session5_skeleton/skeleton_manifest.csv")
    parser.add_argument("--out-dir", type=str, default="experiments/pose/session5_emotion_stgcn")
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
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
    train_rows, val_rows = split_by_group(rows, args.val_ratio, args.seed, args.group_key)
    train_ds = SkeletonEmotionDataset(train_rows, args.seq_len, label2id)
    val_ds = SkeletonEmotionDataset(val_rows, args.seq_len, label2id)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("Empty train/val split. Try another val_ratio, seed, or group_key.")
    edges = resolve_edges(rows, train_ds.num_joints, manifest_csv.parent)
    adjacency = build_adjacency(train_ds.num_joints, edges)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    model = STGCNEmotion(train_ds.in_channels, len(label2id), args.dropout, train_ds.num_joints, adjacency)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=compute_class_weights(train_ds, len(label2id)).to(device), label_smoothing=args.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_uar = -1.0
    best_epoch = 0
    no_improve_epochs = 0
    resolved_group_key = choose_group_key(rows, args.group_key)
    history: List[Dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, optimizer, device, len(label2id))
        va = run_epoch(model, val_loader, criterion, None, device, len(label2id))
        line = {"epoch": epoch, "train_loss": tr["loss"], "train_acc": tr["acc"], "train_macro_f1": tr["macro_f1"], "train_uar": tr["uar"], "val_loss": va["loss"], "val_acc": va["acc"], "val_macro_f1": va["macro_f1"], "val_uar": va["uar"]}
        history.append(line)
        print("[E%03d] train loss=%.4f acc=%.4f f1=%.4f uar=%.4f | val loss=%.4f acc=%.4f f1=%.4f uar=%.4f" % (epoch, line["train_loss"], line["train_acc"], line["train_macro_f1"], line["train_uar"], line["val_loss"], line["val_acc"], line["val_macro_f1"], line["val_uar"]))
        if line["val_uar"] > best_uar:
            best_uar = line["val_uar"]
            best_epoch = epoch
            no_improve_epochs = 0
            torch.save({"model_state": model.state_dict(), "label2id": label2id, "seq_len": args.seq_len, "in_channels": train_ds.in_channels, "num_joints": train_ds.num_joints, "edges": list(edges), "dropout": args.dropout, "group_key": resolved_group_key, "best_epoch": best_epoch, "best_val_uar": best_uar}, out_dir / "best_model.pt")
        else:
            no_improve_epochs += 1
        if args.early_stop_patience > 0 and no_improve_epochs >= args.early_stop_patience:
            print(f"[EARLY_STOP] no improvement for {no_improve_epochs} epochs, best_epoch={best_epoch}")
            break
    with open(out_dir / "history.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    print(f"[DONE] labels={label2id}")
    print(f"[DONE] split_group={resolved_group_key}")
    print(f"[DONE] best_epoch={best_epoch}")
    print(f"[DONE] best_val_uar={best_uar:.4f}")
    print(f"[DONE] best model: {out_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
