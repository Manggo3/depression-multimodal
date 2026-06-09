import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "experiments" / "pose" / "session5_skeleton_shared21" / "skeleton_manifest.csv"
DEFAULT_PYTHON = ROOT.parents[1] / "Software" / "Anaconda3" / "envs" / "lq_fptan" / "python.exe"


MODEL_CONFIGS: Dict[str, Dict[str, str]] = {
    "agcn": {
        "train_script": str(ROOT / "src" / "pose" / "models" / "train_agcn.py"),
        "eval_script": str(ROOT / "src" / "pose" / "eval" / "eval_agcn.py"),
        "display_name": "AGCN",
    },
    "ctrgcn": {
        "train_script": str(ROOT / "src" / "pose" / "models" / "train_ctrgcn.py"),
        "eval_script": str(ROOT / "src" / "pose" / "eval" / "eval_ctrgcn.py"),
        "display_name": "CTR-GCN",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run repeated-seed Session5 pose benchmarks.")
    parser.add_argument("--models", nargs="+", choices=sorted(MODEL_CONFIGS.keys()), default=["agcn", "ctrgcn"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    parser.add_argument("--manifest-csv", type=str, default=str(DEFAULT_MANIFEST))
    parser.add_argument("--out-root", type=str, default=str(ROOT / "experiments" / "pose" / "session5_repeated_seed"))
    parser.add_argument("--python-exe", type=str, default=str(DEFAULT_PYTHON) if DEFAULT_PYTHON.exists() else sys.executable)
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--group-key", type=str, default="dialog")
    parser.add_argument("--lr", type=float, default=0.0, help="Optional override. 0 means use model default.")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="Optional override. 0 means use model default.")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=-1.0, help="Only used by CTR-GCN. Negative means use model default.")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-summary", action="store_true")
    return parser.parse_args()


def run(cmd: List[str]) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT), env=os.environ.copy())


def build_train_cmd(args: argparse.Namespace, model_key: str, seed: int, out_dir: Path) -> List[str]:
    cfg = MODEL_CONFIGS[model_key]
    cmd = [
        args.python_exe,
        cfg["train_script"],
        "--manifest-csv",
        args.manifest_csv,
        "--out-dir",
        str(out_dir),
        "--seq-len",
        str(args.seq_len),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--group-key",
        args.group_key,
        "--val-ratio",
        str(args.val_ratio),
        "--seed",
        str(seed),
        "--label-smoothing",
        str(args.label_smoothing),
        "--early-stop-patience",
        str(args.early_stop_patience),
    ]
    if args.lr > 0:
        cmd.extend(["--lr", str(args.lr)])
    if args.weight_decay > 0:
        cmd.extend(["--weight-decay", str(args.weight_decay)])
    if model_key == "ctrgcn" and args.dropout >= 0:
        cmd.extend(["--dropout", str(args.dropout)])
    return cmd


def build_eval_cmd(args: argparse.Namespace, model_key: str, out_dir: Path) -> List[str]:
    cfg = MODEL_CONFIGS[model_key]
    return [
        args.python_exe,
        cfg["eval_script"],
        "--manifest-csv",
        args.manifest_csv,
        "--checkpoint",
        str(out_dir / "best_model.pt"),
        "--out-dir",
        str(out_dir / "eval"),
        "--split",
        "val",
        "--val-ratio",
        str(args.val_ratio),
        "--group-key",
        args.group_key,
        "--batch-size",
        "64",
    ]


def build_summary_cmd(args: argparse.Namespace, items: List[str], out_csv: Path) -> List[str]:
    return [
        args.python_exe,
        str(ROOT / "scripts" / "report" / "build_pose_backbone_comparison.py"),
        "--items",
        *items,
        "--out-csv",
        str(out_csv),
    ]


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    summary_items: List[str] = []

    for model_key in args.models:
        display_name = MODEL_CONFIGS[model_key]["display_name"]
        for seed in args.seeds:
            out_dir = out_root / f"{model_key}_seed{seed}"
            if not args.skip_train:
                run(build_train_cmd(args, model_key, seed, out_dir))
            if not args.skip_eval:
                run(build_eval_cmd(args, model_key, out_dir))
            summary_items.append(f"IEMOCAP Session5|{display_name}-seed{seed}|repeated_seed|{out_dir}")

    if not args.skip_summary:
        out_csv = out_root / "session5_repeated_seed_summary.csv"
        run(build_summary_cmd(args, summary_items, out_csv))


if __name__ == "__main__":
    main()
