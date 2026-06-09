import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PYTHON = sys.executable

MODEL_CONFIGS: Dict[str, Dict[str, str]] = {
    "agcn": {
        "train_script": str(PROJECT_ROOT / "src" / "pose" / "models" / "train_agcn.py"),
        "pretty": "AGCN",
    },
    "ctrgcn": {
        "train_script": str(PROJECT_ROOT / "src" / "pose" / "models" / "train_ctrgcn.py"),
        "pretty": "CTR-GCN",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run pose warm-start experiment: pretrain -> scratch -> warm-start.")
    parser.add_argument("--model", choices=sorted(MODEL_CONFIGS.keys()), required=True)
    parser.add_argument("--source-manifest-csv", required=True, help="Source/BEAT shared21 manifest")
    parser.add_argument("--target-manifest-csv", required=True, help="Target Session5 manifest")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--source-group-key", default="auto")
    parser.add_argument("--target-group-key", default="dialog")
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--source-epochs", type=int, default=10)
    parser.add_argument("--target-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--source-max-train-samples", type=int, default=0)
    parser.add_argument("--source-max-val-samples", type=int, default=0)
    parser.add_argument("--target-max-train-samples", type=int, default=0)
    parser.add_argument("--target-max-val-samples", type=int, default=0)
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--skip-scratch", action="store_true")
    parser.add_argument("--skip-warm", action="store_true")
    return parser.parse_args()


def run_cmd(cmd: List[str]) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def maybe_arg(cmd: List[str], flag: str, value: int) -> None:
    if value > 0:
        cmd.extend([flag, str(value)])


def main() -> None:
    args = parse_args()
    cfg = MODEL_CONFIGS[args.model]
    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    pretrain_dir = out_root / f"{args.model}_pretrain_source"
    scratch_dir = out_root / f"{args.model}_target_scratch"
    warm_dir = out_root / f"{args.model}_target_warm"

    if not args.skip_pretrain:
        cmd = [
            PYTHON,
            cfg["train_script"],
            "--manifest-csv",
            str(Path(args.source_manifest_csv).expanduser().resolve()),
            "--out-dir",
            str(pretrain_dir),
            "--seq-len",
            str(args.seq_len),
            "--epochs",
            str(args.source_epochs),
            "--batch-size",
            str(args.batch_size),
            "--seed",
            str(args.seed),
            "--group-key",
            args.source_group_key,
            "--num-workers",
            str(args.num_workers),
        ]
        maybe_arg(cmd, "--max-train-samples", args.source_max_train_samples)
        maybe_arg(cmd, "--max-val-samples", args.source_max_val_samples)
        run_cmd(cmd)

    init_checkpoint = pretrain_dir / "best_model.pt"
    if not init_checkpoint.exists() and not args.skip_warm:
        raise FileNotFoundError(f"Warm-start checkpoint not found: {init_checkpoint}")

    if not args.skip_scratch:
        cmd = [
            PYTHON,
            cfg["train_script"],
            "--manifest-csv",
            str(Path(args.target_manifest_csv).expanduser().resolve()),
            "--out-dir",
            str(scratch_dir),
            "--seq-len",
            str(args.seq_len),
            "--epochs",
            str(args.target_epochs),
            "--batch-size",
            str(args.batch_size),
            "--seed",
            str(args.seed),
            "--group-key",
            args.target_group_key,
            "--num-workers",
            str(args.num_workers),
        ]
        maybe_arg(cmd, "--max-train-samples", args.target_max_train_samples)
        maybe_arg(cmd, "--max-val-samples", args.target_max_val_samples)
        run_cmd(cmd)

    if not args.skip_warm:
        cmd = [
            PYTHON,
            cfg["train_script"],
            "--manifest-csv",
            str(Path(args.target_manifest_csv).expanduser().resolve()),
            "--out-dir",
            str(warm_dir),
            "--seq-len",
            str(args.seq_len),
            "--epochs",
            str(args.target_epochs),
            "--batch-size",
            str(args.batch_size),
            "--seed",
            str(args.seed),
            "--group-key",
            args.target_group_key,
            "--num-workers",
            str(args.num_workers),
            "--init-checkpoint",
            str(init_checkpoint),
        ]
        maybe_arg(cmd, "--max-train-samples", args.target_max_train_samples)
        maybe_arg(cmd, "--max-val-samples", args.target_max_val_samples)
        run_cmd(cmd)

    print(f"[DONE] out_root={out_root}")
    print(f"[DONE] pretrain_dir={pretrain_dir}")
    print(f"[DONE] scratch_dir={scratch_dir}")
    print(f"[DONE] warm_dir={warm_dir}")


if __name__ == "__main__":
    main()
