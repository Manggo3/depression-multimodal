import argparse
import csv
from pathlib import Path
from typing import Dict, List


def read_best_history(path: Path, select_by: str) -> Dict[str, str]:
    if not path.exists():
        return {}
    rows = list(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))
    if not rows:
        return {}
    best = max(rows, key=lambda r: float(r.get(select_by, "-1") or "-1"))
    return {
        "selected_by": select_by,
        "best_epoch": best.get("epoch", ""),
        "val_acc": best.get("val_acc", ""),
        "val_macro_f1": best.get("val_macro_f1", ""),
        "val_uar": best.get("val_uar", ""),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build warm-start comparison summary CSV.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--pretrain-dir", required=True)
    parser.add_argument("--scratch-dir", required=True)
    parser.add_argument("--warm-dir", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument(
        "--select-by",
        choices=["val_uar", "val_macro_f1", "val_acc"],
        default="val_uar",
        help="Metric used to pick the best epoch from history.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pretrain_dir = Path(args.pretrain_dir).expanduser().resolve()
    scratch_dir = Path(args.scratch_dir).expanduser().resolve()
    warm_dir = Path(args.warm_dir).expanduser().resolve()

    rows: List[Dict[str, str]] = []
    rows.append(
        {
            "model": args.model,
            "setting": "source_pretrain",
            "model_dir": str(pretrain_dir),
            **read_best_history(pretrain_dir / "history.csv", args.select_by),
        }
    )
    rows.append(
        {
            "model": args.model,
            "setting": "target_scratch",
            "model_dir": str(scratch_dir),
            **read_best_history(scratch_dir / "history.csv", args.select_by),
        }
    )
    rows.append(
        {
            "model": args.model,
            "setting": "target_warm_start",
            "model_dir": str(warm_dir),
            **read_best_history(warm_dir / "history.csv", args.select_by),
        }
    )

    scratch = rows[1]
    warm = rows[2]
    try:
        delta_acc = float(warm["val_acc"]) - float(scratch["val_acc"])
        delta_f1 = float(warm["val_macro_f1"]) - float(scratch["val_macro_f1"])
        delta_uar = float(warm["val_uar"]) - float(scratch["val_uar"])
    except Exception:
        delta_acc = delta_f1 = delta_uar = float("nan")
    rows.append(
        {
            "model": args.model,
            "setting": "warm_minus_scratch",
            "model_dir": "",
            "selected_by": args.select_by,
            "best_epoch": "",
            "val_acc": f"{delta_acc:.6f}" if delta_acc == delta_acc else "",
            "val_macro_f1": f"{delta_f1:.6f}" if delta_f1 == delta_f1 else "",
            "val_uar": f"{delta_uar:.6f}" if delta_uar == delta_uar else "",
        }
    )

    out_csv = Path(args.out_csv).expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", "setting", "model_dir", "selected_by", "best_epoch", "val_acc", "val_macro_f1", "val_uar"]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[DONE] out_csv={out_csv}")


if __name__ == "__main__":
    main()
