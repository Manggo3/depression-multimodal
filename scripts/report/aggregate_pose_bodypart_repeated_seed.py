import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd


PRETTY = {
    "upper_body": "Upper body",
    "torso_arms": "Torso + arms",
    "upper_body_no_hands": "Upper no hands",
    "shared21_full": "Full shared21",
    "no_head": "No head",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Aggregate repeated-seed body-part ablation runs.")
    parser.add_argument("--base-summary-csv", required=True)
    parser.add_argument("--repeated-root", required=True)
    parser.add_argument("--out-all-csv", required=True)
    parser.add_argument("--out-mean-std-csv", required=True)
    return parser.parse_args()


def collect_repeated_rows(root: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for history_csv in root.glob("stgcn_*_seed*/history.csv"):
        run_dir = history_csv.parent
        name = run_dir.name.replace("stgcn_", "", 1)
        subset_name, seed_str = name.rsplit("_seed", 1)
        seed = int(seed_str)
        df = pd.read_csv(history_csv)
        best = df.iloc[int(df["val_uar"].idxmax())]
        rows.append(
            {
                "subset_name": subset_name,
                "pretty_name": PRETTY.get(subset_name, subset_name),
                "seed": seed,
                "best_epoch": int(best["epoch"]),
                "val_acc": float(best["val_acc"]),
                "val_f1": float(best["val_macro_f1"]),
                "val_uar": float(best["val_uar"]),
                "run_dir": str(run_dir),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    base_df = pd.read_csv(args.base_summary_csv)
    base_df["pretty_name"] = base_df["subset_name"].map(PRETTY).fillna(base_df["pretty_name"])
    repeated_rows = collect_repeated_rows(Path(args.repeated_root))
    repeated_df = pd.DataFrame(repeated_rows)
    all_df = pd.concat([base_df, repeated_df], ignore_index=True, sort=False)
    all_df.to_csv(args.out_all_csv, index=False, encoding="utf-8-sig")

    mean_std = (
        all_df.groupby(["subset_name", "pretty_name"], as_index=False)
        .agg(
            num_runs=("val_acc", "size"),
            val_acc_mean=("val_acc", "mean"),
            val_acc_std=("val_acc", "std"),
            val_f1_mean=("val_f1", "mean"),
            val_f1_std=("val_f1", "std"),
            val_uar_mean=("val_uar", "mean"),
            val_uar_std=("val_uar", "std"),
        )
        .sort_values(["val_uar_mean", "val_f1_mean"], ascending=False)
    )
    mean_std.to_csv(args.out_mean_std_csv, index=False, encoding="utf-8-sig")
    print(f"[DONE] all csv: {args.out_all_csv}")
    print(f"[DONE] mean/std csv: {args.out_mean_std_csv}")


if __name__ == "__main__":
    main()
