import argparse
import csv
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
    parser = argparse.ArgumentParser("Run repeated-seed pose transfer experiments: scratch vs warm-start.")
    parser.add_argument("--model", choices=sorted(MODEL_CONFIGS.keys()), required=True)
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--target-manifest-csv", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--group-key", type=str, default="dialog")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--early-stop-patience", type=int, default=4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--skip-scratch", action="store_true")
    parser.add_argument("--skip-warm", action="store_true")
    return parser.parse_args()


def run_cmd(cmd: List[str]) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def build_train_cmd(
    model: str,
    manifest_csv: Path,
    out_dir: Path,
    seed: int,
    args: argparse.Namespace,
    init_checkpoint: str = "",
) -> List[str]:
    cmd = [
        PYTHON,
        MODEL_CONFIGS[model]["train_script"],
        "--manifest-csv",
        str(manifest_csv),
        "--out-dir",
        str(out_dir),
        "--seq-len",
        str(args.seq_len),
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
        "--early-stop-patience",
        str(args.early_stop_patience),
        "--label-smoothing",
        str(args.label_smoothing),
    ]
    if init_checkpoint:
        cmd.extend(["--init-checkpoint", init_checkpoint])
    return cmd


def read_best_history(history_csv: Path, select_by: str) -> Dict[str, float]:
    rows = list(csv.DictReader(history_csv.open("r", encoding="utf-8-sig", newline="")))
    best = max(rows, key=lambda r: float(r.get(select_by, "-1") or "-1"))
    return {
        "best_epoch": int(best["epoch"]),
        "val_acc": float(best["val_acc"]),
        "val_macro_f1": float(best["val_macro_f1"]),
        "val_uar": float(best["val_uar"]),
    }


def build_summary(out_root: Path, model: str, seeds: List[int]) -> None:
    rows: List[Dict[str, object]] = []
    select_metrics = ["val_uar", "val_macro_f1"]
    for seed in seeds:
        scratch_dir = out_root / f"{model}_seed{seed}_scratch"
        warm_dir = out_root / f"{model}_seed{seed}_warm"
        for select_by in select_metrics:
            scratch = read_best_history(scratch_dir / "history.csv", select_by)
            warm = read_best_history(warm_dir / "history.csv", select_by)
            rows.append(
                {
                    "seed": seed,
                    "selected_by": select_by,
                    "scratch_acc": scratch["val_acc"],
                    "scratch_f1": scratch["val_macro_f1"],
                    "scratch_uar": scratch["val_uar"],
                    "warm_acc": warm["val_acc"],
                    "warm_f1": warm["val_macro_f1"],
                    "warm_uar": warm["val_uar"],
                    "delta_acc": warm["val_acc"] - scratch["val_acc"],
                    "delta_f1": warm["val_macro_f1"] - scratch["val_macro_f1"],
                    "delta_uar": warm["val_uar"] - scratch["val_uar"],
                }
            )

    detail_csv = out_root / f"{model}_transfer_repeated_seed_detail.csv"
    with detail_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "seed",
                "selected_by",
                "scratch_acc",
                "scratch_f1",
                "scratch_uar",
                "warm_acc",
                "warm_f1",
                "warm_uar",
                "delta_acc",
                "delta_f1",
                "delta_uar",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    mean_rows: List[Dict[str, object]] = []
    for select_by in select_metrics:
        subset = [r for r in rows if r["selected_by"] == select_by]
        n = len(subset)
        bucket: Dict[str, object] = {"selected_by": select_by}
        for key in ["scratch_acc", "scratch_f1", "scratch_uar", "warm_acc", "warm_f1", "warm_uar", "delta_acc", "delta_f1", "delta_uar"]:
            values = [float(r[key]) for r in subset]
            mean = sum(values) / n
            std = (sum((v - mean) ** 2 for v in values) / n) ** 0.5
            bucket[f"{key}_mean"] = mean
            bucket[f"{key}_std"] = std
        mean_rows.append(bucket)

    mean_csv = out_root / f"{model}_transfer_repeated_seed_mean_std.csv"
    fieldnames = [
        "selected_by",
        "scratch_acc_mean",
        "scratch_acc_std",
        "scratch_f1_mean",
        "scratch_f1_std",
        "scratch_uar_mean",
        "scratch_uar_std",
        "warm_acc_mean",
        "warm_acc_std",
        "warm_f1_mean",
        "warm_f1_std",
        "warm_uar_mean",
        "warm_uar_std",
        "delta_acc_mean",
        "delta_acc_std",
        "delta_f1_mean",
        "delta_f1_std",
        "delta_uar_mean",
        "delta_uar_std",
    ]
    with mean_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(mean_rows)
    print(f"[DONE] detail_csv={detail_csv}")
    print(f"[DONE] mean_csv={mean_csv}")


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_csv = Path(args.target_manifest_csv).expanduser().resolve()

    for seed in args.seeds:
        scratch_dir = out_root / f"{args.model}_seed{seed}_scratch"
        warm_dir = out_root / f"{args.model}_seed{seed}_warm"
        if not args.skip_scratch:
            run_cmd(build_train_cmd(args.model, manifest_csv, scratch_dir, seed, args))
        if not args.skip_warm:
            run_cmd(build_train_cmd(args.model, manifest_csv, warm_dir, seed, args, init_checkpoint=args.source_checkpoint))

    build_summary(out_root, args.model, args.seeds)


if __name__ == "__main__":
    main()
