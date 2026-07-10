# -*- coding: utf-8 -*-
"""Extract handcrafted pose features for traditional classifiers."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

ROOT_DIR = Path(__file__).resolve().parents[2]

import sys

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pose.simple_pose_classifier import PoseFeatureExtractor


LABEL_MAP_3CLASS = {
    "neu": "neutral",
    "ang": "negative",
    "sad": "negative",
    "hap": "positive",
}

LABEL_MAP_NEGATIVE = {
    "neu": "non-risk",
    "hap": "non-risk",
    "ang": "negative-risk",
    "sad": "negative-risk",
}

LABEL_MAP_4CLASS = {
    "neu": "neutral",
    "ang": "angry",
    "sad": "sad",
    "hap": "happy",
}

SUBSETS = {
    "upper_body_head": list(range(0, 17)),
    "upper_body_with_hands": list(range(0, 23)),
    "upper_body_no_hands": [11, 12, 13, 14, 15, 16],
}

TASK_ALIASES = {
    "three_class": "three_class",
    "neutral_binary": "three_class",
    "negative_risk_binary": "negative_risk_binary",
    "four_class": "four_class",
}


def canonical_task_name(task: str) -> str:
    """Return the canonical task name while keeping old CLI aliases working."""
    try:
        return TASK_ALIASES[task]
    except KeyError as exc:
        raise ValueError(f"Unsupported task: {task}") from exc


def map_label(raw_label: str, task: str) -> str:
    """Map raw 4-class labels to the requested task space."""
    task = canonical_task_name(task)
    if task == "three_class":
        return LABEL_MAP_3CLASS[raw_label]
    if task == "negative_risk_binary":
        return LABEL_MAP_NEGATIVE[raw_label]
    if task == "four_class":
        return LABEL_MAP_4CLASS[raw_label]
    raise ValueError(f"Unsupported task: {task}")


def resolve_group(row: Dict[str, str]) -> str:
    """Resolve a stable group id for split fallback."""
    for key in ("speaker", "subject", "dialog", "utt_id"):
        value = row.get(key, "").strip()
        if value:
            return value
    return row["utt_id"]


def assign_split_by_group(rows: List[Dict[str, str]]) -> List[str]:
    """Assign deterministic splits when the manifest has no explicit split column."""
    groups = sorted({resolve_group(row) for row in rows})
    if not groups:
        return []

    n_groups = len(groups)
    train_end = max(1, int(round(n_groups * 0.7)))
    val_end = max(train_end + 1, int(round(n_groups * 0.85)))
    split_map = {}
    for idx, group in enumerate(groups):
        if idx < train_end:
            split_map[group] = "train"
        elif idx < val_end:
            split_map[group] = "val"
        else:
            split_map[group] = "test"
    return [split_map[resolve_group(row)] for row in rows]


def load_rows(manifest_csv: Path) -> List[Dict[str, str]]:
    """Load manifest rows."""
    with open(manifest_csv, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def apply_subset(keypoints: np.ndarray, subset_name: str) -> np.ndarray:
    """Select or remap subset joints to the 23-joint expected layout."""
    seq = np.asarray(keypoints, dtype=np.float32)
    if subset_name == "upper_body_with_hands":
        return seq[:, :23, :]

    if subset_name == "upper_body_head":
        out = np.zeros((seq.shape[0], 23, seq.shape[2]), dtype=np.float32)
        out[:, :17, :] = seq[:, :17, :]
        return out

    if subset_name == "upper_body_no_hands":
        out = np.zeros((seq.shape[0], 23, seq.shape[2]), dtype=np.float32)
        for src_idx in range(0, 11):
            out[:, src_idx, :] = seq[:, src_idx, :]
        for src_idx in range(11, 17):
            out[:, src_idx, :] = seq[:, src_idx, :]
        return out

    raise ValueError(f"Unsupported subset_name: {subset_name}")


def extract_one_record(
    row: Dict[str, str],
    split: str,
    subset: str,
    task: str,
    min_frames: int,
) -> Optional[Dict[str, object]]:
    """Extract one row into a flat feature record."""
    raw_label = row.get("label", "").strip()
    if raw_label not in LABEL_MAP_4CLASS:
        return None

    num_frames = int(float(row.get("num_frames", 0) or 0))
    if num_frames < min_frames:
        return None

    seq_path = ROOT_DIR / row["seq_path"]
    if not seq_path.exists():
        seq_path = Path(row["seq_path"])
    if not seq_path.exists():
        return None

    keypoints = np.load(seq_path)["keypoints"].astype(np.float32)
    keypoints = apply_subset(keypoints, subset)
    extracted = PoseFeatureExtractor().extract(keypoints)
    task_name = canonical_task_name(task)
    label = map_label(raw_label, task_name)

    record: Dict[str, object] = {
        "sample_id": row.get("utt_id", row.get("sample_id", "")),
        "utt_id": row.get("utt_id", ""),
        "dialog": row.get("dialog", ""),
        "speaker": row.get("speaker", ""),
        "subject": row.get("subject", ""),
        "dataset": row.get("dataset", ""),
        "split": split,
        "group": resolve_group(row),
        "seq_path": str(seq_path),
        "label_raw": raw_label,
        "label": label,
        "task": task_name,
        "num_frames": num_frames,
        "src_fps": float(row.get("src_fps", 0) or 0),
    }
    record.update(extracted.features)
    return record


def extract_one_record_from_tuple(args: Tuple[Dict[str, str], str, str, str, int]) -> Optional[Dict[str, object]]:
    """Pickle-friendly wrapper for process pools."""
    return extract_one_record(*args)


def main():
    parser = argparse.ArgumentParser("Extract pose classic features")
    parser.add_argument("--manifest-csv", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument(
        "--task",
        type=str,
        default="three_class",
        choices=sorted(TASK_ALIASES.keys()),
        help="Task space. 'neutral_binary' is kept as a backward-compatible alias of 'three_class'.",
    )
    parser.add_argument("--subset", type=str, default="upper_body_head", choices=sorted(SUBSETS.keys()))
    parser.add_argument("--min-frames", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--num-workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = parser.parse_args()

    manifest_csv = Path(args.manifest_csv).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    task_name = canonical_task_name(args.task)
    rows = load_rows(manifest_csv)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    if not rows:
        raise ValueError(f"No rows found in {manifest_csv}")

    if "split" in rows[0] and any(row.get("split", "").strip() for row in rows):
        splits = [row.get("split", "").strip() or "train" for row in rows]
    else:
        splits = assign_split_by_group(rows)

    records: List[Dict[str, object]] = []

    tasks: List[Tuple[Dict[str, str], str, str, str, int]] = [
        (row, split, args.subset, task_name, args.min_frames) for row, split in zip(rows, splits)
    ]

    if args.num_workers <= 1:
        for task in tasks:
            record = extract_one_record(*task)
            if record is not None:
                records.append(record)
    else:
        with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
            for idx, record in enumerate(pool.map(extract_one_record_from_tuple, tasks, chunksize=32), start=1):
                if record is not None:
                    records.append(record)
                if idx % 1000 == 0:
                    print(f"[INFO] processed={idx}, kept={len(records)}")

    if not records:
        raise ValueError("No valid records were extracted")

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "features.csv", index=False, encoding="utf-8-sig")

    summary = {
        "manifest_csv": str(manifest_csv),
        "out_dir": str(out_dir),
        "task": task_name,
        "task_alias": args.task,
        "subset": args.subset,
        "rows": int(len(df)),
        "splits": df["split"].value_counts().to_dict(),
        "labels": df["label"].value_counts().to_dict(),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(df.head(3).to_string())
    print(summary)


if __name__ == "__main__":
    main()
