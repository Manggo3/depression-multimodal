import argparse
import json
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError as e:
    raise RuntimeError("Please install pytorch first: pip install torch") from e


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


def load_sequence(seq_path: Path, seq_len: int) -> np.ndarray:
    arr = np.load(seq_path)["keypoints"].astype(np.float32)
    arr = normalize_pose(arr)
    arr = temporal_resize(arr, seq_len)
    arr = np.transpose(arr, (2, 0, 1))
    return arr.astype(np.float32)


def load_model(checkpoint_path: Path, device: str):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    label2id = {str(k): int(v) for k, v in ckpt["label2id"].items()}
    id2label = {v: k for k, v in label2id.items()}
    edges = [tuple(edge) for edge in ckpt["edges"]]
    adjacency = build_adjacency(int(ckpt["num_joints"]), edges)
    model = STGCNEmotion(
        int(ckpt["in_channels"]),
        len(label2id),
        float(ckpt.get("dropout", 0.3)),
        int(ckpt["num_joints"]),
        adjacency,
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, id2label, ckpt


def predict_one(model, id2label: Dict[int, str], seq: np.ndarray, device: str):
    x = torch.from_numpy(seq).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].detach().cpu().numpy()
    idx = int(np.argmax(probs))
    return {
        "pred_label": id2label[idx],
        "pred_score": float(probs[idx]),
        "confidences": {id2label[i]: float(probs[i]) for i in range(len(id2label))},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Single-file ST-GCN skeleton emotion inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--seq-path", type=str, required=True, help="Path to one .npz skeleton file")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-json", type=str, default="", help="Optional output json path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    seq_path = Path(args.seq_path).expanduser().resolve()
    model, id2label, ckpt = load_model(ckpt_path, args.device)
    seq = load_sequence(seq_path, int(ckpt["seq_len"]))
    result = predict_one(model, id2label, seq, args.device)
    payload = {
        "sequence": str(seq_path),
        "checkpoint": str(ckpt_path),
        "pred_label": result["pred_label"],
        "pred_score": result["pred_score"],
        "confidences": result["confidences"],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.save_json:
        out_path = Path(args.save_json).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
