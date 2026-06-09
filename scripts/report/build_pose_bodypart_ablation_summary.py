import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

PRETTY = {
    "shared21_full": "Full shared21",
    "upper_body": "Upper body",
    "upper_body_no_hands": "Upper no hands",
    "torso_arms": "Torso + arms",
    "no_head": "No head",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Summarize pose body-part ablation runs.")
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-png", required=True)
    return parser.parse_args()


def collect_rows(runs_root: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for run_dir in sorted(runs_root.glob("stgcn_*")):
        history_csv = run_dir / "history.csv"
        if not history_csv.exists():
            continue
        df = pd.read_csv(history_csv)
        best_idx = df["val_uar"].idxmax()
        best = df.iloc[int(best_idx)]
        subset_name = run_dir.name.replace("stgcn_", "", 1)
        rows.append(
            {
                "subset_name": subset_name,
                "pretty_name": PRETTY.get(subset_name, subset_name),
                "best_epoch": int(best["epoch"]),
                "val_acc": float(best["val_acc"]),
                "val_f1": float(best["val_macro_f1"]),
                "val_uar": float(best["val_uar"]),
                "run_dir": str(run_dir),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["val_uar", "val_f1", "val_acc"], ascending=False).reset_index(drop=True)
    return out


def build_chart(df: pd.DataFrame, out_path: Path) -> None:
    order = ["shared21_full", "upper_body", "upper_body_no_hands", "torso_arms", "no_head"]
    plot_df = df.set_index("subset_name").loc[order].reset_index()
    labels = [PRETTY[s] for s in plot_df["subset_name"]]
    x = range(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    ax.bar([i - width for i in x], plot_df["val_acc"], width=width, color="#2E86AB", label="ACC")
    ax.bar(list(x), plot_df["val_f1"], width=width, color="#F18F01", label="F1")
    ax.bar([i + width for i in x], plot_df["val_uar"], width=width, color="#6C9A8B", label="UAR")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=10, ha="right")
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("Best val score")
    ax.set_title("Session5 Body-Part Ablation (ST-GCN, best by val UAR)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    runs_root = Path(args.runs_root)
    out_csv = Path(args.out_csv)
    out_png = Path(args.out_png)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = collect_rows(runs_root)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    if not df.empty:
        build_chart(df, out_png)
    print(f"[DONE] csv: {out_csv}")
    print(f"[DONE] png: {out_png}")


if __name__ == "__main__":
    main()
