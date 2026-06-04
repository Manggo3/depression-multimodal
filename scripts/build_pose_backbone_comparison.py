import argparse
import csv
from pathlib import Path
from typing import Dict, List


def read_metrics_csv(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        row = next(csv.DictReader(f), None)
    return row or {}


def read_history_best(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    rows = list(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))
    if not rows:
        return {}
    best = max(rows, key=lambda r: float(r.get("val_uar", "-1") or "-1"))
    return {
        "best_epoch_by_val_uar": best.get("epoch", ""),
        "best_val_acc_in_history": best.get("val_acc", ""),
        "best_val_macro_f1_in_history": best.get("val_macro_f1", ""),
        "best_val_uar_in_history": best.get("val_uar", ""),
    }


def infer_eval_metrics(model_dir: Path) -> Path:
    candidates = [
        model_dir / "eval" / "metrics.csv",
        model_dir / "eval_dialog" / "metrics.csv",
        model_dir / "metrics.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def parse_model_item(item: str) -> Dict[str, str]:
    parts = item.split("|")
    if len(parts) != 4:
        raise ValueError(f"Expected 'benchmark|model|role|path', got: {item}")
    benchmark, model_name, role, raw_path = parts
    model_dir = Path(raw_path).expanduser().resolve()
    return {
        "benchmark": benchmark.strip(),
        "model_name": model_name.strip(),
        "role": role.strip(),
        "model_dir": str(model_dir),
    }


def main():
    parser = argparse.ArgumentParser("Build pose backbone comparison summary CSV.")
    parser.add_argument("--items", nargs="+", required=True, help="benchmark|model|role|path")
    parser.add_argument("--out-csv", type=str, required=True)
    args = parser.parse_args()

    rows: List[Dict[str, str]] = []
    for item in args.items:
        meta = parse_model_item(item)
        model_dir = Path(meta["model_dir"])
        history = read_history_best(model_dir / "history.csv")
        metrics = read_metrics_csv(infer_eval_metrics(model_dir))
        rows.append(
            {
                "benchmark": meta["benchmark"],
                "model_name": meta["model_name"],
                "role": meta["role"],
                "model_dir": meta["model_dir"],
                "history_csv_exists": str((model_dir / "history.csv").exists()),
                "eval_metrics_exists": str(bool(metrics)),
                "best_epoch_by_val_uar": history.get("best_epoch_by_val_uar", ""),
                "best_val_acc_in_history": history.get("best_val_acc_in_history", ""),
                "best_val_macro_f1_in_history": history.get("best_val_macro_f1_in_history", ""),
                "best_val_uar_in_history": history.get("best_val_uar_in_history", ""),
                "eval_split": metrics.get("split", ""),
                "eval_num_samples": metrics.get("num_samples", ""),
                "eval_acc": metrics.get("acc", ""),
                "eval_macro_f1": metrics.get("macro_f1", ""),
                "eval_uar": metrics.get("uar", ""),
            }
        )

    out_csv = Path(args.out_csv).expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "benchmark",
        "model_name",
        "role",
        "model_dir",
        "history_csv_exists",
        "eval_metrics_exists",
        "best_epoch_by_val_uar",
        "best_val_acc_in_history",
        "best_val_macro_f1_in_history",
        "best_val_uar_in_history",
        "eval_split",
        "eval_num_samples",
        "eval_acc",
        "eval_macro_f1",
        "eval_uar",
    ]
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[DONE] out_csv={out_csv}")


if __name__ == "__main__":
    main()
