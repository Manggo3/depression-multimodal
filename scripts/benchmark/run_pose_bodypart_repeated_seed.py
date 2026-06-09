import argparse
import subprocess
import sys
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PYTHON = sys.executable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run repeated-seed ST-GCN body-part ablation experiments.")
    parser.add_argument("--dataset", choices=["session5", "kinematic"], default="session5")
    parser.add_argument("--subsets", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--group-key", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def dataset_root(dataset: str) -> Path:
    return PROJECT_ROOT / "experiments" / "pose" / "bodypart_ablation" / dataset


def run_cmd(cmd: List[str]) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    subset_root = dataset_root(args.dataset)
    out_root = PROJECT_ROOT / "experiments" / "pose" / "bodypart_ablation_repeated_seed" / args.dataset
    out_root.mkdir(parents=True, exist_ok=True)
    for subset_name in args.subsets:
        manifest_csv = subset_root / subset_name / "skeleton_manifest.csv"
        if not manifest_csv.exists():
            raise FileNotFoundError(f"Missing subset manifest: {manifest_csv}")
        for seed in args.seeds:
            out_dir = out_root / f"stgcn_{subset_name}_seed{seed}"
            cmd = [
                PYTHON,
                str(PROJECT_ROOT / "src" / "pose" / "models" / "train_stgcn.py"),
                "--manifest-csv",
                str(manifest_csv),
                "--out-dir",
                str(out_dir),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--seed",
                str(seed),
                "--group-key",
                args.group_key,
                "--num-workers",
                str(args.num_workers),
            ]
            run_cmd(cmd)


if __name__ == "__main__":
    main()
