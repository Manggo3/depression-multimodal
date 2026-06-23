import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PYTHON = sys.executable
READINESS_JSON = PROJECT_ROOT / "experiments" / "pose" / "stage3_status" / "external_transfer_readiness.json"
TARGET_MANIFEST_CANDIDATES = [
    PROJECT_ROOT / "experiments" / "pose" / "transfer" / "manifests" / "session5_skeleton_shared21_fixed" / "skeleton_manifest.csv",
    PROJECT_ROOT / "experiments" / "pose" / "data" / "session5_skeleton_shared21" / "skeleton_manifest.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Run the stage-3 external transfer pipeline: readiness -> file-info -> shared21 -> warm-start -> summary."
    )
    parser.add_argument("--dataset", choices=["beat", "imigue"], default="beat")
    parser.add_argument("--model", choices=["agcn", "ctrgcn"], default="agcn")
    parser.add_argument("--check-only", action="store_true", help="Only validate whether the source dataset is ready.")
    parser.add_argument("--source-root", type=str, default="", help="Optional explicit source root override.")
    parser.add_argument("--languages", nargs="+", default=["chinese"])
    parser.add_argument("--scenarios", nargs="+", default=["speech", "conversation"])
    parser.add_argument("--drop-non4class", action="store_true", default=True)
    parser.add_argument("--target-fps", type=float, default=15.0)
    parser.add_argument("--max-frames", type=int, default=256)
    parser.add_argument("--source-epochs", type=int, default=10)
    parser.add_argument("--target-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--source-group-key", type=str, default="actor")
    parser.add_argument("--target-group-key", type=str, default="dialog")
    parser.add_argument("--source-max-train-samples", type=int, default=0)
    parser.add_argument("--source-max-val-samples", type=int, default=0)
    parser.add_argument("--target-max-train-samples", type=int, default=0)
    parser.add_argument("--target-max-val-samples", type=int, default=0)
    return parser.parse_args()


def run_cmd(cmd):
    print("[RUN]", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, check=True)


def load_readiness() -> Dict[str, object]:
    if not READINESS_JSON.exists():
        run_cmd([PYTHON, str(PROJECT_ROOT / "scripts" / "utils" / "check_pose_external_transfer_readiness.py")])
    return json.loads(READINESS_JSON.read_text(encoding="utf-8"))


def resolve_target_manifest() -> Path:
    for path in TARGET_MANIFEST_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError("No usable target Session5 shared21 manifest found.")


def resolve_source_root(args: argparse.Namespace, readiness: Dict[str, object]) -> Path:
    if args.source_root:
        return Path(args.source_root).expanduser().resolve()
    key = "BEAT" if args.dataset == "beat" else "iMiGUE"
    info = readiness.get("datasets", {}).get(key, {})
    if not info or info.get("status") != "raw_bvh_ready":
        raise RuntimeError(f"{key} raw BVH dataset is not ready. Current status={info.get('status', 'missing')}")
    return Path(info["path"]).expanduser().resolve()


def main() -> None:
    args = parse_args()
    if args.dataset == "imigue":
        raise NotImplementedError("iMiGUE orchestration is not wired yet. Keep it as a stage-3 transfer backup source.")

    readiness = load_readiness()
    if args.check_only:
        try:
            source_root = resolve_source_root(args, readiness)
            print(f"[READY] dataset={args.dataset} path={source_root}")
        except RuntimeError as exc:
            print(f"[NOT_READY] {exc}")
        return
    source_root = resolve_source_root(args, readiness)
    target_manifest = resolve_target_manifest()

    meta_dir = PROJECT_ROOT / "datasets" / "beat_transfer_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    file_info_csv = meta_dir / "beat_chinese_file_info.csv"
    shared21_dir = PROJECT_ROOT / "experiments" / "pose" / "beat_chinese_shared21"
    out_root = PROJECT_ROOT / "experiments" / "pose" / "warmstart" / f"{args.model}_from_beat"
    summary_csv = out_root / f"{args.model}_warmstart_summary.csv"

    build_file_info_cmd = [
        PYTHON,
        str(PROJECT_ROOT / "scripts" / "data" / "build_beat_file_info.py"),
        "--bvh-root",
        str(source_root),
        "--out-csv",
        str(file_info_csv),
        "--languages",
        *args.languages,
        "--scenarios",
        *args.scenarios,
    ]
    if args.drop_non4class:
        build_file_info_cmd.append("--drop-non4class")
    run_cmd(build_file_info_cmd)

    run_cmd(
        [
            PYTHON,
            str(PROJECT_ROOT / "scripts" / "data" / "kinematic_bvh_to_manifest.py"),
            "--raw-dir",
            str(source_root),
            "--bvh-dir",
            str(source_root),
            "--info-csv",
            str(file_info_csv),
            "--out-dir",
            str(shared21_dir),
            "--mode",
            "4class",
            "--target-fps",
            str(args.target_fps),
            "--max-frames",
            str(args.max_frames),
        ]
    )

    warm_cmd = [
        PYTHON,
        str(PROJECT_ROOT / "scripts" / "benchmark" / "run_pose_warmstart_experiment.py"),
        "--model",
        args.model,
        "--source-manifest-csv",
        str(shared21_dir / "skeleton_manifest.csv"),
        "--target-manifest-csv",
        str(target_manifest),
        "--out-root",
        str(out_root),
        "--source-group-key",
        args.source_group_key,
        "--target-group-key",
        args.target_group_key,
        "--source-epochs",
        str(args.source_epochs),
        "--target-epochs",
        str(args.target_epochs),
        "--batch-size",
        str(args.batch_size),
        "--seed",
        str(args.seed),
        "--num-workers",
        str(args.num_workers),
    ]
    if args.source_max_train_samples > 0:
        warm_cmd.extend(["--source-max-train-samples", str(args.source_max_train_samples)])
    if args.source_max_val_samples > 0:
        warm_cmd.extend(["--source-max-val-samples", str(args.source_max_val_samples)])
    if args.target_max_train_samples > 0:
        warm_cmd.extend(["--target-max-train-samples", str(args.target_max_train_samples)])
    if args.target_max_val_samples > 0:
        warm_cmd.extend(["--target-max-val-samples", str(args.target_max_val_samples)])
    run_cmd(warm_cmd)

    run_cmd(
        [
            PYTHON,
            str(PROJECT_ROOT / "scripts" / "report" / "build_pose_warmstart_summary.py"),
            "--model",
            args.model.upper() if args.model == "agcn" else "CTR-GCN",
            "--pretrain-dir",
            str(out_root / f"{args.model}_pretrain_source"),
            "--scratch-dir",
            str(out_root / f"{args.model}_target_scratch"),
            "--warm-dir",
            str(out_root / f"{args.model}_target_warm"),
            "--out-csv",
            str(summary_csv),
        ]
    )

    print(f"[DONE] source_root={source_root}")
    print(f"[DONE] target_manifest={target_manifest}")
    print(f"[DONE] file_info_csv={file_info_csv}")
    print(f"[DONE] shared21_dir={shared21_dir}")
    print(f"[DONE] out_root={out_root}")
    print(f"[DONE] summary_csv={summary_csv}")


if __name__ == "__main__":
    main()
