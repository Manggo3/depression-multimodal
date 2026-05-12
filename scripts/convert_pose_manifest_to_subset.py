import argparse
import csv
import json
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np


SHARED21_NAMES = [
    "pelvis",
    "spine",
    "spine_upper",
    "neck",
    "head",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "left_hip",
    "left_knee",
    "left_ankle",
    "right_hip",
    "right_knee",
    "right_ankle",
    "left_thumb",
    "left_index",
    "right_thumb",
    "right_index",
]

SHARED21_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (2, 5),
    (5, 6),
    (6, 7),
    (2, 8),
    (8, 9),
    (9, 10),
    (0, 11),
    (11, 12),
    (12, 13),
    (0, 14),
    (14, 15),
    (15, 16),
    (7, 17),
    (7, 18),
    (10, 19),
    (10, 20),
]


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_manifest(path: Path, rows: Sequence[Dict[str, str]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_float32(seq: np.ndarray) -> np.ndarray:
    arr = np.asarray(seq, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 4:
        raise ValueError(f"Expected [T, V, C>=4], got {arr.shape}")
    return arr[:, :, :4]


def midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * (a + b)


def lerp(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    return (1.0 - alpha) * a + alpha * b


def convert_33_to_shared21(seq: np.ndarray) -> np.ndarray:
    arr = as_float32(seq)
    if arr.shape[1] != 33:
        raise ValueError(f"Expected 33-joint MediaPipe sequence, got {arr.shape}")

    left_hip = arr[:, 23]
    right_hip = arr[:, 24]
    left_shoulder = arr[:, 11]
    right_shoulder = arr[:, 12]
    shoulder_mid = midpoint(left_shoulder, right_shoulder)
    hip_mid = midpoint(left_hip, right_hip)

    out = np.zeros((arr.shape[0], len(SHARED21_NAMES), 4), dtype=np.float32)
    out[:, 0] = hip_mid
    out[:, 1] = lerp(hip_mid, shoulder_mid, 0.35)
    out[:, 2] = shoulder_mid
    out[:, 3] = lerp(shoulder_mid, arr[:, 0], 0.35)
    out[:, 4] = arr[:, 0]
    out[:, 5] = left_shoulder
    out[:, 6] = arr[:, 13]
    out[:, 7] = arr[:, 15]
    out[:, 8] = right_shoulder
    out[:, 9] = arr[:, 14]
    out[:, 10] = arr[:, 16]
    out[:, 11] = left_hip
    out[:, 12] = arr[:, 25]
    out[:, 13] = arr[:, 27]
    out[:, 14] = right_hip
    out[:, 15] = arr[:, 26]
    out[:, 16] = arr[:, 28]
    out[:, 17] = arr[:, 21]
    out[:, 18] = arr[:, 19]
    out[:, 19] = arr[:, 22]
    out[:, 20] = arr[:, 20]
    return out


BVH59_INDEX = {
    "pelvis": 0,
    "spine": 7,
    "spine_upper": 10,
    "neck": 11,
    "head": 12,
    "left_shoulder": 36,
    "left_elbow": 38,
    "left_wrist": 39,
    "right_shoulder": 13,
    "right_elbow": 15,
    "right_wrist": 16,
    "left_hip": 4,
    "left_knee": 5,
    "left_ankle": 6,
    "right_hip": 1,
    "right_knee": 2,
    "right_ankle": 3,
    "left_thumb": 42,
    "left_index": 46,
    "right_thumb": 19,
    "right_index": 23,
}


def convert_59_to_shared21(seq: np.ndarray) -> np.ndarray:
    arr = as_float32(seq)
    if arr.shape[1] != 59:
        raise ValueError(f"Expected 59-joint BVH sequence, got {arr.shape}")
    out = np.zeros((arr.shape[0], len(SHARED21_NAMES), 4), dtype=np.float32)
    for i, name in enumerate(SHARED21_NAMES):
        out[:, i] = arr[:, BVH59_INDEX[name]]
    return out


def resolve_converter(arr: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    num_joints = int(arr.shape[1])
    if num_joints == 33:
        return convert_33_to_shared21
    if num_joints == 59:
        return convert_59_to_shared21
    raise ValueError(f"Unsupported num_joints={num_joints}; only 33 and 59 are supported")


def convert_manifest(manifest_csv: Path, out_dir: Path) -> Path:
    rows = read_manifest(manifest_csv)
    if not rows:
        raise RuntimeError(f"No rows found in {manifest_csv}")

    seq_dir = out_dir / "skeleton_npz"
    seq_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = out_dir / "skeleton_manifest.csv"

    converted_rows: List[Dict[str, str]] = []
    kept = 0
    skipped = 0

    for row in rows:
        seq_path = Path(row["seq_path"]).expanduser()
        if not seq_path.exists():
            skipped += 1
            continue

        arr = np.load(seq_path)["keypoints"].astype(np.float32)
        try:
            converter = resolve_converter(arr)
            subset = converter(arr)
        except Exception as exc:
            print(f"[WARN] skip {row.get('utt_id', seq_path.stem)}: {exc}")
            skipped += 1
            continue

        out_npz = seq_dir / f"{seq_path.stem}.npz"
        np.savez_compressed(out_npz, keypoints=subset)

        new_row = dict(row)
        new_row["seq_path"] = str(out_npz.resolve())
        new_row["num_joints"] = str(len(SHARED21_NAMES))
        new_row["subset_name"] = "shared21"
        converted_rows.append(new_row)
        kept += 1

        if kept % 100 == 0:
            print(f"[INFO] kept={kept}, skipped={skipped}")

    fieldnames = list(rows[0].keys())
    if "num_joints" not in fieldnames:
        fieldnames.append("num_joints")
    if "subset_name" not in fieldnames:
        fieldnames.append("subset_name")
    write_manifest(manifest_out, converted_rows, fieldnames)

    spec = {
        "subset_name": "shared21",
        "num_joints": len(SHARED21_NAMES),
        "joint_names": SHARED21_NAMES,
        "edges": SHARED21_EDGES,
        "supported_sources": {
            "mediapipe33": "direct subset + simple torso interpolation",
            "bvh59": "direct joint subset mapping",
        },
    }
    (out_dir / "subset_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[DONE] kept={kept}, skipped={skipped}, out={manifest_out.resolve()}")
    return manifest_out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Convert 33-joint or 59-joint skeleton manifests into shared 21-joint subset")
    parser.add_argument("--manifest-csv", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert_manifest(
        manifest_csv=Path(args.manifest_csv).expanduser().resolve(),
        out_dir=Path(args.out_dir).expanduser().resolve(),
    )


if __name__ == "__main__":
    main()
