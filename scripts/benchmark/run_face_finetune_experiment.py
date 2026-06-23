import argparse
import subprocess
import sys
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parent.parent.parent


def run(cmd: List[str]) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_args():
    parser = argparse.ArgumentParser("Run face fine-tuning experiment")
    parser.add_argument("--python-exe", type=str, default=sys.executable)
    parser.add_argument("--model-id", type=str, default="mo-thecreator/vit-Facial-Expression-Recognition")
    parser.add_argument("--out-dir", type=str, default="experiments/face_finetune/emotiontalk_mothecreator")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    return parser.parse_args()


def maybe_arg(cmd: List[str], key: str, value: int) -> None:
    if value > 0:
        cmd.extend([key, str(value)])


def main():
    args = parse_args()
    out_dir = (ROOT / args.out_dir).resolve()
    train_dir = out_dir / "train"
    eval_dir = out_dir / "eval_emotiontalk"

    train_cmd = [
        args.python_exe,
        str(ROOT / "src" / "face" / "train_face_classifier.py"),
        "--train-path",
        str(ROOT / "datasets" / "emotiontalk" / "manifests" / "face_emotiontalk_4class_train.csv"),
        "--val-path",
        str(ROOT / "datasets" / "emotiontalk" / "manifests" / "face_emotiontalk_4class_val.csv"),
        "--model-id",
        args.model_id,
        "--out-dir",
        str(train_dir),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--seed",
        str(args.seed),
    ]
    if args.use_class_weights:
        train_cmd.append("--use-class-weights")
    maybe_arg(train_cmd, "--max-train-samples", args.max_train_samples)
    maybe_arg(train_cmd, "--max-val-samples", args.max_val_samples)
    run(train_cmd)

    eval_cmd = [
        args.python_exe,
        str(ROOT / "src" / "face" / "eval_face_classifier.py"),
        "--data-path",
        str(ROOT / "datasets" / "emotiontalk" / "manifests" / "face_emotiontalk_4class_test.csv"),
        "--checkpoint",
        str(train_dir / "best_checkpoint"),
        "--out-dir",
        str(eval_dir),
        "--batch-size",
        str(args.batch_size),
    ]
    maybe_arg(eval_cmd, "--max-samples", args.max_test_samples)
    run(eval_cmd)
    print(f"[DONE] out_dir={out_dir}")


if __name__ == "__main__":
    main()
