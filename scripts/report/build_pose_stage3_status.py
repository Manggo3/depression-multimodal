import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
POSE_ROOT = PROJECT_ROOT / "experiments" / "pose"
INPUT_CSV = POSE_ROOT / "warmstart_dryrun_comparison.csv"
OUT_DIR = POSE_ROOT / "stage3_status"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_CSV)

    delta = df[df["setting"] == "warm_minus_scratch"].copy()
    delta["val_acc"] = pd.to_numeric(delta["val_acc"], errors="coerce")
    delta["val_macro_f1"] = pd.to_numeric(delta["val_macro_f1"], errors="coerce")
    delta["val_uar"] = pd.to_numeric(delta["val_uar"], errors="coerce")

    chart_path = OUT_DIR / "warmstart_dryrun_deltas.png"
    x = range(len(delta))
    width = 0.22
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.bar([i - width for i in x], delta["val_acc"], width=width, label="ACC", color="#2E86AB")
    ax.bar(x, delta["val_macro_f1"], width=width, label="F1", color="#F18F01")
    ax.bar([i + width for i in x], delta["val_uar"], width=width, label="UAR", color="#6C9A8B")
    ax.axhline(0.0, color="#666666", linewidth=1.0)
    ax.set_xticks(list(x))
    ax.set_xticklabels(delta["model"].tolist())
    ax.set_ylabel("Warm minus scratch")
    ax.set_title("Stage-3 Warm-Start Dry-Run Delta")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(chart_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    status = {
        "stage3_status": "technical_validation_completed",
        "real_beat_completed": False,
        "source_domain": "pseudo-BEAT built from Kinematic Actors Emotions",
        "artifacts": {
            "comparison_csv": str(INPUT_CSV),
            "delta_chart": str(chart_path),
        },
        "models": {},
        "next_step": "Run the same AGCN/CTR-GCN warm-start protocol on the real BEAT Chinese subset.",
    }
    for _, row in delta.iterrows():
        status["models"][row["model"]] = {
            "warm_minus_scratch": {
                "acc": float(row["val_acc"]),
                "f1": float(row["val_macro_f1"]),
                "uar": float(row["val_uar"]),
            }
        }

    json_path = OUT_DIR / "stage3_status.json"
    json_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# 姿态阶段三状态摘要",
        "",
        "- 当前状态：`technical_validation_completed`",
        "- 真实 `BEAT` 正式迁移：`未完成`",
        "- 当前源域：`pseudo-BEAT built from Kinematic Actors Emotions`",
        "",
        "## Dry-Run Delta",
        "",
    ]
    for model, payload in status["models"].items():
        d = payload["warm_minus_scratch"]
        md_lines.append(
            f"- `{model}`：`ACC {d['acc']:.6f} / F1 {d['f1']:.6f} / UAR {d['uar']:.6f}`"
        )
    md_lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- comparison csv: `{INPUT_CSV}`",
            f"- delta chart: `{chart_path}`",
            f"- status json: `{json_path}`",
            "",
            "## Interpretation",
            "",
            "- 这里只能说明阶段三的主流程已经可运行。",
            "- `CTR-GCN` 在 tiny pseudo-source 下出现正向 delta，值得在真实 `BEAT` 上复核。",
            "- `AGCN` 当前 dry-run 未显示增益，不等于正式迁移无效。",
        ]
    )
    md_path = OUT_DIR / "stage3_status.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"[DONE] chart={chart_path}")
    print(f"[DONE] json={json_path}")
    print(f"[DONE] md={md_path}")


if __name__ == "__main__":
    main()
