import argparse
import csv
import statistics
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Aggregate repeated-seed pose benchmark results.")
    parser.add_argument("--input-csv", type=str, required=True)
    parser.add_argument("--out-csv", type=str, required=True)
    return parser.parse_args()


def base_model_name(model_name: str) -> str:
    for suffix in ("-seed42", "-seed52", "-seed62", "-det10"):
        if model_name.endswith(suffix):
            return model_name[: -len(suffix)]
    if "-seed" in model_name:
        return model_name.split("-seed", 1)[0]
    return model_name


def as_float(row: Dict[str, str], key: str) -> float:
    return float((row.get(key) or "").strip())


def main() -> None:
    args = parse_args()
    input_csv = Path(args.input_csv).expanduser().resolve()
    out_csv = Path(args.out_csv).expanduser().resolve()

    rows = list(csv.DictReader(input_csv.open("r", encoding="utf-8-sig", newline="")))
    grouped: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(base_model_name(row["model_name"]), []).append(row)

    out_rows: List[Dict[str, str]] = []
    for model_name, items in sorted(grouped.items()):
        accs = [as_float(r, "eval_acc") for r in items]
        f1s = [as_float(r, "eval_macro_f1") for r in items]
        uars = [as_float(r, "eval_uar") for r in items]
        out_rows.append(
            {
                "model_name": model_name,
                "num_runs": str(len(items)),
                "eval_acc_mean": f"{statistics.mean(accs):.6f}",
                "eval_acc_std": f"{statistics.pstdev(accs):.6f}",
                "eval_macro_f1_mean": f"{statistics.mean(f1s):.6f}",
                "eval_macro_f1_std": f"{statistics.pstdev(f1s):.6f}",
                "eval_uar_mean": f"{statistics.mean(uars):.6f}",
                "eval_uar_std": f"{statistics.pstdev(uars):.6f}",
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_name",
        "num_runs",
        "eval_acc_mean",
        "eval_acc_std",
        "eval_macro_f1_mean",
        "eval_macro_f1_std",
        "eval_uar_mean",
        "eval_uar_std",
    ]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"[DONE] out_csv={out_csv}")


if __name__ == "__main__":
    main()
