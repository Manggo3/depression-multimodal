import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


DEFAULT_LABEL_ORDER = ["ang", "sad", "neu", "hap", "fear", "disg", "surp"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export shared21 pose manifest into graph-backbone tensors for 2s-AGCN / CTR-GCN style models."
    )
    parser.add_argument("--manifest-csv", required=True, help="Input skeleton_manifest.csv")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--seq-len", type=int, default=96, help="Temporal length after resize")
    parser.add_argument("--group-key", type=str, default="auto", help="Grouping key for split")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio by groups")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--channels",
        type=str,
        default="xyzv",
        choices=["xyz", "xyzv"],
        help="Export channel set: xyz or xyzv",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_label_mapping(rows: Sequence[Dict[str, str]]) -> Dict[str, int]:
    labels = sorted(
        {r["label"] for r in rows},
        key=lambda x: (DEFAULT_LABEL_ORDER.index(x) if x in DEFAULT_LABEL_ORDER else 999, x),
    )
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
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], str]:
    resolved_group_key = choose_group_key(rows, group_key)
    groups = sorted({(r.get(resolved_group_key) or "").strip() or r["utt_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * val_ratio)))
    val_groups = set(groups[:n_val])
    train_rows = [r for r in rows if ((r.get(resolved_group_key) or "").strip() or r["utt_id"]) not in val_groups]
    val_rows = [r for r in rows if ((r.get(resolved_group_key) or "").strip() or r["utt_id"]) in val_groups]
    return train_rows, val_rows, resolved_group_key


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


def build_tensor(seq_path: Path, seq_len: int, channels: str) -> np.ndarray:
    arr = np.load(seq_path)["keypoints"].astype(np.float32)
    arr = normalize_pose(arr)
    arr = temporal_resize(arr, seq_len)
    if channels == "xyz":
        arr = arr[:, :, :3]
    elif channels == "xyzv":
        arr = arr[:, :, :4]
    else:
        raise ValueError(f"Unsupported channels: {channels}")
    arr = np.transpose(arr, (2, 0, 1))  # C,T,V
    arr = np.expand_dims(arr, axis=-1)  # C,T,V,M=1
    return arr.astype(np.float32)


def export_split(
    rows: Sequence[Dict[str, str]],
    label2id: Dict[str, int],
    seq_len: int,
    channels: str,
    data_path: Path,
    labels_path: Path,
) -> Dict[str, object]:
    tensors: List[np.ndarray] = []
    labels: List[int] = []
    utt_ids: List[str] = []
    group_values: List[str] = []
    for row in rows:
        seq_path = Path(row["seq_path"])
        tensors.append(build_tensor(seq_path, seq_len, channels))
        labels.append(label2id[row["label"]])
        utt_ids.append(row["utt_id"])
        group_values.append(
            (row.get("group_id") or row.get("actor") or row.get("dialog") or row.get("speaker") or row["utt_id"])
        )
    data = np.stack(tensors, axis=0) if tensors else np.zeros((0, 4 if channels == "xyzv" else 3, seq_len, 0, 1), dtype=np.float32)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(data_path, data)
    labels_payload = {
        "utt_ids": utt_ids,
        "labels": labels,
        "group_values": group_values,
    }
    labels_path.write_text(json.dumps(labels_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "num_samples": len(rows),
        "data_shape": list(data.shape),
        "data_path": str(data_path),
        "labels_path": str(labels_path),
    }


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    manifest_csv = Path(args.manifest_csv)
    out_dir = Path(args.out_dir)
    rows = load_manifest(manifest_csv)
    label2id = build_label_mapping(rows)
    train_rows, val_rows, resolved_group_key = split_by_group(rows, args.val_ratio, args.seed, args.group_key)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_info = export_split(
        train_rows,
        label2id,
        args.seq_len,
        args.channels,
        out_dir / "train_data.npy",
        out_dir / "train_labels.json",
    )
    val_info = export_split(
        val_rows,
        label2id,
        args.seq_len,
        args.channels,
        out_dir / "val_data.npy",
        out_dir / "val_labels.json",
    )

    metadata = {
        "source_manifest": str(manifest_csv),
        "seq_len": args.seq_len,
        "channels": args.channels,
        "group_key": resolved_group_key,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "label2id": label2id,
        "train": train_info,
        "val": val_info,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
