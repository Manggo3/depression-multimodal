import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build repeated-seed pose report artifacts.")
    parser.add_argument("--summary-all-csv", type=str, required=True)
    parser.add_argument("--mean-std-csv", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    return parser.parse_args()


def extract_seed(model_name: str) -> int:
    if "-seed" not in model_name:
        return -1
    return int(model_name.split("-seed", 1)[1])


def base_model_name(model_name: str) -> str:
    return model_name.split("-seed", 1)[0]


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "grid.linewidth": 0.6,
            "figure.dpi": 160,
            "savefig.dpi": 300,
        }
    )


def build_seed_trend_plot(df_all: pd.DataFrame, out_path: Path) -> None:
    metrics = [
        ("eval_acc", "ACC"),
        ("eval_macro_f1", "F1"),
        ("eval_uar", "UAR"),
    ]
    colors = {"AGCN": "#d1495b", "CTR-GCN": "#2b6cb0"}
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), constrained_layout=True)

    for ax, (metric_col, metric_label) in zip(axes, metrics):
        for model_name in ["AGCN", "CTR-GCN"]:
            sub = df_all[df_all["base_model"] == model_name].sort_values("seed")
            ax.plot(
                sub["seed"],
                sub[metric_col],
                marker="o",
                linewidth=1.8,
                markersize=5,
                color=colors[model_name],
                label=model_name,
            )
        ax.set_title(metric_label)
        ax.set_xlabel("Seed")
        ax.set_ylabel(metric_label)
        ax.set_xticks(sorted(df_all["seed"].unique()))
        ax.set_ylim(0.0, min(1.0, df_all[metric_col].max() + 0.08))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("Session5 repeated-seed trends for pose backbones", y=1.10, fontsize=12)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_mean_std_plot(df_mean: pd.DataFrame, out_path: Path) -> None:
    metrics = [
        ("eval_acc_mean", "eval_acc_std", "ACC"),
        ("eval_macro_f1_mean", "eval_macro_f1_std", "F1"),
        ("eval_uar_mean", "eval_uar_std", "UAR"),
    ]
    colors = {"AGCN": "#d1495b", "CTR-GCN": "#2b6cb0"}

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), constrained_layout=True)
    order = ["AGCN", "CTR-GCN"]
    x = range(len(order))

    for ax, (mean_col, std_col, title) in zip(axes, metrics):
        means = [float(df_mean.loc[df_mean["model_name"] == model, mean_col].iloc[0]) for model in order]
        stds = [float(df_mean.loc[df_mean["model_name"] == model, std_col].iloc[0]) for model in order]
        ax.bar(
            list(x),
            means,
            yerr=stds,
            capsize=4,
            color=[colors[m] for m in order],
            width=0.58,
            alpha=0.9,
        )
        ax.set_xticks(list(x), order)
        ax.set_title(f"{title} mean ± std")
        ax.set_ylim(0.0, min(1.0, max(means) + max(stds) + 0.12))
        for idx, mean in enumerate(means):
            ax.text(idx, mean + stds[idx] + 0.015, f"{mean:.3f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Session5 repeated-seed summary (5 seeds)", y=1.06, fontsize=12)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_markdown_summary(
    df_all: pd.DataFrame,
    df_mean: pd.DataFrame,
    out_path: Path,
    summary_all_csv: Path,
    mean_std_csv: Path,
) -> None:
    agcn = df_mean[df_mean["model_name"] == "AGCN"].iloc[0]
    ctr = df_mean[df_mean["model_name"] == "CTR-GCN"].iloc[0]
    lines = [
        "# Session5 Pose Repeated-Seed Summary",
        "",
        "## Inputs",
        "",
        f"- Per-seed summary: `{summary_all_csv}`",
        f"- Mean/std summary: `{mean_std_csv}`",
        "",
        "## Current 5-seed result",
        "",
        f"- `AGCN`: `ACC {float(agcn['eval_acc_mean']):.4f} ± {float(agcn['eval_acc_std']):.4f}` / `F1 {float(agcn['eval_macro_f1_mean']):.4f} ± {float(agcn['eval_macro_f1_std']):.4f}` / `UAR {float(agcn['eval_uar_mean']):.4f} ± {float(agcn['eval_uar_std']):.4f}`",
        f"- `CTR-GCN`: `ACC {float(ctr['eval_acc_mean']):.4f} ± {float(ctr['eval_acc_std']):.4f}` / `F1 {float(ctr['eval_macro_f1_mean']):.4f} ± {float(ctr['eval_macro_f1_std']):.4f}` / `UAR {float(ctr['eval_uar_mean']):.4f} ± {float(ctr['eval_uar_std']):.4f}`",
        "",
        "## Interpretation",
        "",
        "- `CTR-GCN` has a slightly higher mean `ACC`, but the variance is still clearly larger.",
        "- `AGCN` has better mean `F1` and mean `UAR`, and both metrics are more stable across seeds.",
        "- On the current `Session5` repeated-seed evidence, `AGCN` is the safer stage-two recommendation if the selection criterion prioritizes average performance and stability instead of best single-run score.",
        "",
        "## Per-seed table",
        "",
        "| Model | Seed | ACC | F1 | UAR |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in df_all.sort_values(["base_model", "seed"]).iterrows():
        lines.append(
            f"| `{row['base_model']}` | {int(row['seed'])} | {row['eval_acc']:.4f} | {row['eval_macro_f1']:.4f} | {row['eval_uar']:.4f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(Path(args.summary_all_csv).expanduser().resolve())
    summary_all_csv = Path(args.summary_all_csv).expanduser().resolve()
    df_all["base_model"] = df_all["model_name"].map(base_model_name)
    df_all["seed"] = df_all["model_name"].map(extract_seed)
    for col in ["eval_acc", "eval_macro_f1", "eval_uar"]:
        df_all[col] = df_all[col].astype(float)

    mean_std_csv = Path(args.mean_std_csv).expanduser().resolve()
    df_mean = pd.read_csv(mean_std_csv)

    set_style()
    build_seed_trend_plot(df_all, out_dir / "session5_repeated_seed_trends.png")
    build_mean_std_plot(df_mean, out_dir / "session5_repeated_seed_mean_std.png")
    build_markdown_summary(
        df_all,
        df_mean,
        out_dir / "session5_repeated_seed_summary.md",
        summary_all_csv,
        mean_std_csv,
    )
    print(f"[DONE] out_dir={out_dir}")


if __name__ == "__main__":
    main()
