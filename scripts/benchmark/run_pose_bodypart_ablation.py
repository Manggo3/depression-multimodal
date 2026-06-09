import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PYTHON = sys.executable

DATASET_CONFIGS = {
    "session5": {
        "manifest_csv": PROJECT_ROOT / "experiments" / "pose" / "session5_skeleton_shared21" / "skeleton_manifest.csv",
        "subset_spec": PROJECT_ROOT / "experiments" / "pose" / "session5_skeleton_shared21" / "subset_spec.json",
        "subset_root": PROJECT_ROOT / "experiments" / "pose" / "bodypart_ablation" / "session5",
        "train_root": PROJECT_ROOT / "experiments" / "pose" / "bodypart_ablation_runs" / "session5",
    },
    "kinematic": {
        "manifest_csv": PROJECT_ROOT / "experiments" / "pose" / "kinematic_actors_shared21" / "skeleton_manifest.csv",
        "subset_spec": PROJECT_ROOT / "experiments" / "pose" / "kinematic_actors_shared21" / "subset_spec.json",
        "subset_root": PROJECT_ROOT / "experiments" / "pose" / "bodypart_ablation" / "kinematic",
        "train_root": PROJECT_ROOT / "experiments" / "pose" / "bodypart_ablation_runs" / "kinematic",
    },
}

SUBSETS = [
    "shared21_full",
    "upper_body",
    "upper_body_no_hands",
    "torso_arms",
    "no_head",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Prepare and optionally run body-part ablation experiments.")
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASET_CONFIGS.keys()), default=["session5"])
    parser.add_argument("--subsets", nargs="+", choices=SUBSETS, default=SUBSETS)
    parser.add_argument("--prepare-only", action="store_true", help="Only build subset manifests, do not train.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-key", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def run_cmd(cmd: List[str]) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def build_subset_manifests(dataset: str, subsets: List[str]) -> List[Dict[str, str]]:
    cfg = DATASET_CONFIGS[dataset]
    out_rows = []
    for subset_name in subsets:
        out_dir = cfg["subset_root"] / subset_name
        cmd = [
            PYTHON,
            str(PROJECT_ROOT / "scripts" / "build_pose_subset_manifest.py"),
            "--manifest-csv",
            str(cfg["manifest_csv"]),
            "--subset-spec",
            str(cfg["subset_spec"]),
            "--out-dir",
            str(out_dir),
            "--subset-name",
            subset_name,
        ]
        run_cmd(cmd)
        out_rows.append(
            {
                "dataset": dataset,
                "subset_name": subset_name,
                "manifest_csv": str(out_dir / "skeleton_manifest.csv"),
                "subset_spec": str(out_dir / "subset_spec.json"),
            }
        )
    return out_rows


def run_stgcn_for_subsets(dataset: str, subset_rows: List[Dict[str, str]], args: argparse.Namespace) -> None:
    cfg = DATASET_CONFIGS[dataset]
    for row in subset_rows:
        subset_name = row["subset_name"]
        out_dir = cfg["train_root"] / f"stgcn_{subset_name}"
        cmd = [
            PYTHON,
            str(PROJECT_ROOT / "src" / "pose" / "models" / "train_stgcn.py"),
            "--manifest-csv",
            row["manifest_csv"],
            "--out-dir",
            str(out_dir),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--seed",
            str(args.seed),
            "--group-key",
            args.group_key,
            "--num-workers",
            str(args.num_workers),
        ]
        run_cmd(cmd)


def write_index(rows: List[Dict[str, str]]) -> Path:
    out_path = PROJECT_ROOT / "experiments" / "pose" / "bodypart_ablation" / "subset_index.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    args = parse_args()
    all_rows: List[Dict[str, str]] = []
    for dataset in args.datasets:
        subset_rows = build_subset_manifests(dataset, args.subsets)
        all_rows.extend(subset_rows)
        if not args.prepare_only:
            run_stgcn_for_subsets(dataset, subset_rows, args)
    index_path = write_index(all_rows)
    print(f"[DONE] subset index: {index_path}")


if __name__ == "__main__":
    main()
