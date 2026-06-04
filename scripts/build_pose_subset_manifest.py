import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


PREDEFINED_SUBSETS: Dict[str, Sequence[str]] = {
    "shared21_full": (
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
    ),
    "upper_body": (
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
        "left_thumb",
        "left_index",
        "right_thumb",
        "right_index",
    ),
    "upper_body_no_hands": (
        "spine",
        "spine_upper",
        "neck",
        "head",
        "left_shoulder",
        "left_elbow",
        "right_shoulder",
        "right_elbow",
    ),
    "torso_arms": (
        "pelvis",
        "spine",
        "spine_upper",
        "neck",
        "left_shoulder",
        "left_elbow",
        "right_shoulder",
        "right_elbow",
    ),
    "no_head": (
        "pelvis",
        "spine",
        "spine_upper",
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
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a joint-subset skeleton manifest from a shared21 pose manifest."
    )
    parser.add_argument("--manifest-csv", required=True, help="Input shared21 skeleton_manifest.csv")
    parser.add_argument("--subset-spec", required=True, help="Input subset_spec.json for shared21")
    parser.add_argument("--out-dir", required=True, help="Output directory for subset manifest and npz files")
    parser.add_argument(
        "--subset-name",
        required=True,
        choices=sorted(PREDEFINED_SUBSETS.keys()),
        help="Predefined joint subset name.",
    )
    return parser.parse_args()


def load_subset_spec(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_edges(indices: Sequence[int], edges: Sequence[Sequence[int]]) -> List[Tuple[int, int]]:
    old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(indices)}
    new_edges: List[Tuple[int, int]] = []
    for edge in edges:
        a, b = int(edge[0]), int(edge[1])
        if a in old_to_new and b in old_to_new:
            new_edges.append((old_to_new[a], old_to_new[b]))
    return new_edges


def filter_npz(input_path: Path, output_path: Path, keep_indices: Sequence[int]) -> None:
    data = np.load(input_path)
    keypoints = data["keypoints"].astype(np.float32)
    subset = keypoints[:, keep_indices, :]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, keypoints=subset)


def main() -> None:
    args = parse_args()
    manifest_csv = Path(args.manifest_csv)
    subset_spec_path = Path(args.subset_spec)
    out_dir = Path(args.out_dir)
    subset_name = args.subset_name

    spec = load_subset_spec(subset_spec_path)
    joint_names = list(spec["joint_names"])
    edges = list(spec["edges"])
    keep_joint_names = list(PREDEFINED_SUBSETS[subset_name])
    missing = [name for name in keep_joint_names if name not in joint_names]
    if missing:
        raise ValueError(f"Subset {subset_name} contains unknown joints: {missing}")

    keep_indices = [joint_names.index(name) for name in keep_joint_names]
    subset_edges = ensure_edges(keep_indices, edges)
    subset_spec = {
        "subset_name": subset_name,
        "num_joints": len(keep_indices),
        "joint_names": keep_joint_names,
        "edges": subset_edges,
        "source_subset": spec.get("subset_name", "shared21"),
    }

    rows: List[Dict[str, str]] = []
    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        for row in reader:
            seq_path = Path(row["seq_path"])
            new_seq_path = out_dir / "skeleton_npz" / seq_path.name
            filter_npz(seq_path, new_seq_path, keep_indices)
            row["seq_path"] = str(new_seq_path)
            row["num_joints"] = str(len(keep_indices))
            row["subset_name"] = subset_name
            rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = out_dir / "skeleton_manifest.csv"
    with out_manifest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    (out_dir / "subset_spec.json").write_text(
        json.dumps(subset_spec, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps({"out_manifest": str(out_manifest), "num_rows": len(rows), "subset_name": subset_name}, ensure_ascii=False))


if __name__ == "__main__":
    main()
