import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT.parents[1] / "Software" / "Anaconda3" / "envs" / "lq_multiEmo" / "python.exe"


DATASET_CONFIGS: Dict[str, Dict[str, object]] = {
    "kinematic": {
        "benchmark_name": "Kinematic Actors Emotions",
        "manifest_csv": ROOT / "experiments" / "pose" / "kinematic_actors_shared21" / "skeleton_manifest.csv",
        "group_key": "actor",
        "val_ratio": "0.2",
        "seq_len": "96",
        "batch_size": "16",
        "epochs": "35",
        "num_workers": "0",
        "agcn_out": ROOT / "experiments" / "pose" / "kinematic_actors_shared21_agcn",
        "ctrgcn_out": ROOT / "experiments" / "pose" / "kinematic_actors_shared21_ctrgcn",
    },
    "session5": {
        "benchmark_name": "IEMOCAP Session5",
        "manifest_csv": ROOT / "experiments" / "pose" / "session5_skeleton_shared21" / "skeleton_manifest.csv",
        "group_key": "dialog",
        "val_ratio": "0.2",
        "seq_len": "96",
        "batch_size": "16",
        "epochs": "35",
        "num_workers": "0",
        "agcn_out": ROOT / "experiments" / "pose" / "session5_shared21_agcn_dialog",
        "ctrgcn_out": ROOT / "experiments" / "pose" / "session5_shared21_ctrgcn_dialog",
    },
}

BASELINE_ITEMS: Dict[str, List[str]] = {
    "kinematic": [
        f"Kinematic Actors Emotions|BiLSTM|baseline|{ROOT / 'experiments' / 'pose' / 'kinematic_actors_shared21_bilstm'}",
        f"Kinematic Actors Emotions|ST-GCN|baseline|{ROOT / 'experiments' / 'pose' / 'kinematic_actors_shared21_stgcn'}",
    ],
    "session5": [
        f"IEMOCAP Session5|BiLSTM|baseline|{ROOT / 'experiments' / 'pose' / 'session5_shared21_bilstm_dialog'}",
        f"IEMOCAP Session5|ST-GCN|baseline|{ROOT / 'experiments' / 'pose' / 'session5_shared21_stgcn_dialog'}",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run stage-2 pose backbone benchmarks.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["kinematic", "session5"],
        choices=sorted(DATASET_CONFIGS.keys()),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["agcn", "ctrgcn"],
        choices=["agcn", "ctrgcn"],
    )
    parser.add_argument("--smoke", action="store_true", help="Run tiny CPU-friendly smoke settings.")
    parser.add_argument("--epochs", type=int, default=0, help="Override epochs.")
    parser.add_argument("--batch-size", type=int, default=0, help="Override batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="Override num workers.")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-summary", action="store_true")
    parser.add_argument("--python-exe", type=str, default="", help="Override python executable for training/eval subprocesses.")
    return parser.parse_args()


def run(cmd: List[str]) -> None:
    print("[RUN]", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT), env=os.environ.copy())


def ensure_python(override: str = "") -> str:
    if override:
        return override
    if PYTHON.exists():
        return str(PYTHON)
    return sys.executable


def build_train_cmd(model: str, cfg: Dict[str, object], args: argparse.Namespace) -> List[str]:
    py = ensure_python(args.python_exe)
    script_name = "train_agcn.py" if model == "agcn" else "train_ctrgcn.py"
    out_dir = cfg["agcn_out"] if model == "agcn" else cfg["ctrgcn_out"]
    cmd = [
        py,
        str(ROOT / "src" / "pose" / "models" / script_name),
        "--manifest-csv",
        str(cfg["manifest_csv"]),
        "--out-dir",
        str(out_dir),
        "--seq-len",
        str(cfg["seq_len"]),
        "--epochs",
        str(args.epochs or cfg["epochs"]),
        "--batch-size",
        str(args.batch_size or cfg["batch_size"]),
        "--num-workers",
        str(args.num_workers or cfg["num_workers"]),
        "--group-key",
        str(cfg["group_key"]),
        "--val-ratio",
        str(cfg["val_ratio"]),
    ]
    if args.smoke:
        cmd.extend(["--max-train-samples", "32", "--max-val-samples", "16"])
        cmd[cmd.index("--epochs") + 1] = "1"
        cmd[cmd.index("--batch-size") + 1] = "8"
    return cmd


def build_eval_cmd(model: str, cfg: Dict[str, object], python_exe: str = "") -> List[str]:
    py = ensure_python(python_exe)
    if model == "agcn":
        script_name = "eval_agcn.py"
        out_dir = Path(cfg["agcn_out"])
    else:
        script_name = "eval_ctrgcn.py"
        out_dir = Path(cfg["ctrgcn_out"])
    return [
        py,
        str(ROOT / "src" / "pose" / "eval" / script_name),
        "--manifest-csv",
        str(cfg["manifest_csv"]),
        "--checkpoint",
        str(out_dir / "best_model.pt"),
        "--out-dir",
        str(out_dir / "eval"),
        "--split",
        "val",
        "--val-ratio",
        str(cfg["val_ratio"]),
        "--group-key",
        str(cfg["group_key"]),
        "--batch-size",
        "64",
    ]


def build_summary_cmd(items: List[str], out_csv: Path, python_exe: str = "") -> List[str]:
    py = ensure_python(python_exe)
    return [
        py,
        str(ROOT / "scripts" / "report" / "build_pose_backbone_comparison.py"),
        "--items",
        *items,
        "--out-csv",
        str(out_csv),
    ]


def main() -> None:
    args = parse_args()
    summary_items: List[str] = []

    for dataset_key in args.datasets:
        cfg = DATASET_CONFIGS[dataset_key]
        benchmark_name = str(cfg["benchmark_name"])
        summary_items.extend(BASELINE_ITEMS.get(dataset_key, []))
        for model in args.models:
            out_dir = Path(cfg["agcn_out"] if model == "agcn" else cfg["ctrgcn_out"])
            role = "formal_benchmark"
            if args.smoke:
                out_dir = out_dir.parent / f"{out_dir.name}_smoke"
                role = "smoke_test"
                if model == "agcn":
                    cfg = {**cfg, "agcn_out": out_dir}
                else:
                    cfg = {**cfg, "ctrgcn_out": out_dir}
            if not args.skip_train:
                run(build_train_cmd(model, cfg, args))
            if not args.skip_eval:
                run(build_eval_cmd(model, cfg, args.python_exe))
            summary_items.append(f"{benchmark_name}|{model.upper() if model == 'agcn' else 'CTR-GCN'}|{role}|{out_dir}")

    if not args.skip_summary:
        dataset_suffix = "_".join(args.datasets)
        out_csv = ROOT / "experiments" / "pose" / f"pose_backbone_comparison_{dataset_suffix}.csv"
        run(build_summary_cmd(summary_items, out_csv, args.python_exe))


if __name__ == "__main__":
    main()
