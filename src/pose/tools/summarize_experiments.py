import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def read_history_best(history_csv: Path) -> Optional[Dict[str, str]]:
    if not history_csv.exists():
        return None
    rows: List[Dict[str, str]] = []
    with open(history_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    if not rows:
        return None

    def key_fn(r: Dict[str, str]) -> float:
        try:
            return float(r.get("val_uar", "-1"))
        except ValueError:
            return -1.0

    best = max(rows, key=key_fn)
    out = {
        "best_epoch_by_val_uar": best.get("epoch", ""),
        "best_val_acc_in_history": best.get("val_acc", ""),
        "best_val_macro_f1_in_history": best.get("val_macro_f1", ""),
        "best_val_uar_in_history": best.get("val_uar", ""),
    }
    return out


def read_eval_metrics(metrics_csv: Path) -> Dict[str, str]:
    if not metrics_csv.exists():
        return {
            "eval_split": "",
            "eval_num_samples": "",
            "eval_acc": "",
            "eval_macro_f1": "",
            "eval_uar": "",
        }
    with open(metrics_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        row = next(reader, None)
    if row is None:
        return {
            "eval_split": "",
            "eval_num_samples": "",
            "eval_acc": "",
            "eval_macro_f1": "",
            "eval_uar": "",
        }
    return {
        "eval_split": row.get("split", ""),
        "eval_num_samples": row.get("num_samples", ""),
        "eval_acc": row.get("acc", ""),
        "eval_macro_f1": row.get("macro_f1", ""),
        "eval_uar": row.get("uar", ""),
    }


def parse_model_item(item: str) -> Tuple[str, Path]:
    if "=" in item:
        name, p = item.split("=", 1)
        return name.strip(), Path(p.strip()).expanduser().resolve()
    p = Path(item).expanduser().resolve()
    return p.name, p


def main():
    parser = argparse.ArgumentParser("Summarize emotion experiment results into one CSV.")
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="List model dirs. Format: name=path or just path.",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="experiments/pose/experiment_summary.csv",
    )
    args = parser.parse_args()

    out_csv = Path(args.out_csv).expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    merged_rows: List[Dict[str, str]] = []
    for item in args.models:
        model_name, model_dir = parse_model_item(item)
        history_csv = model_dir / "history.csv"
        eval_metrics_csv = model_dir / "eval" / "metrics.csv"
        best = read_history_best(history_csv)
        eval_m = read_eval_metrics(eval_metrics_csv)

        row = {
            "model_name": model_name,
            "model_dir": str(model_dir),
            "history_csv_exists": str(history_csv.exists()),
            "eval_metrics_exists": str(eval_metrics_csv.exists()),
            "best_epoch_by_val_uar": "",
            "best_val_acc_in_history": "",
            "best_val_macro_f1_in_history": "",
            "best_val_uar_in_history": "",
            "eval_split": eval_m["eval_split"],
            "eval_num_samples": eval_m["eval_num_samples"],
            "eval_acc": eval_m["eval_acc"],
            "eval_macro_f1": eval_m["eval_macro_f1"],
            "eval_uar": eval_m["eval_uar"],
        }
        if best is not None:
            row.update(best)
        merged_rows.append(row)

    fields = [
        "model_name",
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
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(merged_rows)

    print(f"[DONE] summary_csv={out_csv}")
    for r in merged_rows:
        print(
            "[ROW] %s | best_val_uar=%s | eval_uar=%s"
            % (r["model_name"], r["best_val_uar_in_history"], r["eval_uar"])
        )


if __name__ == "__main__":
    main()
