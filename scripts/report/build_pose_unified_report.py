import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "reports" / "pose_selection_unified"

CURRENT_CSV = PROJECT_ROOT / "experiments" / "pose" / "pose_backbone_comparison_current.csv"
REPEATED_ALL_CSV = (
    PROJECT_ROOT
    / "experiments"
    / "pose"
    / "session5_repeated_seed_pilot"
    / "session5_repeated_seed_summary_all.csv"
)
REPEATED_MEAN_STD_CSV = (
    PROJECT_ROOT
    / "experiments"
    / "pose"
    / "session5_repeated_seed_pilot"
    / "session5_repeated_seed_mean_std.csv"
)
BODYPART_SUMMARY_CSV = (
    PROJECT_ROOT
    / "experiments"
    / "pose"
    / "bodypart_ablation_runs"
    / "session5_bodypart_ablation_summary.csv"
)
BODYPART_REPEATED_MEAN_STD_CSV = (
    PROJECT_ROOT
    / "experiments"
    / "pose"
    / "bodypart_ablation_repeated_seed"
    / "session5_bodypart_repeated_seed_mean_std.csv"
)
WARMSTART_DRYRUN_CSV = PROJECT_ROOT / "experiments" / "pose" / "warmstart_dryrun_comparison.csv"
WARMSTART_STAGE3_MD = PROJECT_ROOT / "experiments" / "pose" / "stage3_status" / "stage3_status.md"
WARMSTART_STAGE3_CHART = PROJECT_ROOT / "experiments" / "pose" / "stage3_status" / "warmstart_dryrun_deltas.png"
EXTERNAL_TRANSFER_READINESS_MD = (
    PROJECT_ROOT / "experiments" / "pose" / "stage3_status" / "external_transfer_readiness.md"
)
EXTERNAL_TRANSFER_READINESS_JSON = (
    PROJECT_ROOT / "experiments" / "pose" / "stage3_status" / "external_transfer_readiness.json"
)
GOAL_STATUS_MD = PROJECT_ROOT / "experiments" / "pose" / "goal_status" / "pose_goal_status.md"

MODEL_LABELS = {
    "BiLSTM": "BiLSTM",
    "ST-GCN": "ST-GCN",
    "AGCN": "2s-AGCN / AAGCN",
    "CTR-GCN": "CTR-GCN",
}

MODEL_SOURCES = [
    ["BiLSTM", "项目内已有自训练基线", "本地实现：src/pose/models/train_bilstm.py"],
    ["ST-GCN", "项目内已有自训练基线；原始方法来自 yysijie", "https://github.com/yysijie/st-gcn"],
    ["2s-AGCN / AAGCN", "lshiwjx 官方仓库；本地已适配 shared21 训练入口", "https://github.com/lshiwjx/2s-agcn"],
    ["CTR-GCN", "Uason-Chen 官方仓库；本地已适配 shared21 训练入口", "https://github.com/Uason-Chen/CTR-GCN"],
    ["MediaPipe Pose", "Google MediaPipe", "https://developers.google.com/mediapipe/solutions/vision/pose_landmarker"],
]

DATASET_ROWS = [
    [
        "IEMOCAP Session5",
        "主 benchmark",
        "https://sail.usc.edu/iemocap/",
        "现有姿态主线最完整，已具备 shared21 骨架、分组划分与主结果。",
    ],
    [
        "Kinematic Actors Emotions",
        "补充 benchmark",
        "https://www.nature.com/articles/s41597-020-00635-7",
        "干净、可控、骨架原生，适合看 backbone 本体能力，但场景理想化。",
    ],
    [
        "BEAT",
        "阶段三迁移源",
        "https://github.com/PantoMatrix/BEAT",
        "包含 body motion、audio、text、emotion，可做 warm-start，不直接与主表混排。",
    ],
]


def fmt(v: float, digits: int = 4) -> str:
    return f"{float(v):.{digits}f}"


def setup_doc_style(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

    style = doc.styles["Normal"]
    style.font.name = "宋体"
    style.font.size = Pt(11)
    style.paragraph_format.line_spacing = 1.5
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def small_font(cell, size=8):
    for p in cell.paragraphs:
        for r in p.runs:
            r.font.size = Pt(size)


def bold_font(cell, size=9):
    for p in cell.paragraphs:
        for r in p.runs:
            r.font.size = Pt(size)
            r.font.bold = True


def add_table(doc: Document, headers: List[str], rows: List[List[str]]):
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers), style="Light Grid Accent 1")
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, text in enumerate(headers):
        table.rows[0].cells[j].text = text
        bold_font(table.rows[0].cells[j])
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            table.rows[i + 1].cells[j].text = str(text)
            small_font(table.rows[i + 1].cells[j])
    doc.add_paragraph()
    return table


def load_data() -> Dict[str, pd.DataFrame]:
    current = pd.read_csv(CURRENT_CSV)
    repeated_all = pd.read_csv(REPEATED_ALL_CSV)
    repeated_mean_std = pd.read_csv(REPEATED_MEAN_STD_CSV)
    bodypart = pd.read_csv(BODYPART_SUMMARY_CSV) if BODYPART_SUMMARY_CSV.exists() else pd.DataFrame()
    bodypart_repeated = (
        pd.read_csv(BODYPART_REPEATED_MEAN_STD_CSV) if BODYPART_REPEATED_MEAN_STD_CSV.exists() else pd.DataFrame()
    )
    warmstart = pd.read_csv(WARMSTART_DRYRUN_CSV) if WARMSTART_DRYRUN_CSV.exists() else pd.DataFrame()
    return {
        "current": current,
        "repeated_all": repeated_all,
        "repeated_mean_std": repeated_mean_std,
        "bodypart": bodypart,
        "bodypart_repeated": bodypart_repeated,
        "warmstart": warmstart,
    }


def load_readiness_status() -> Dict[str, object]:
    if EXTERNAL_TRANSFER_READINESS_JSON.exists():
        return json.loads(EXTERNAL_TRANSFER_READINESS_JSON.read_text(encoding="utf-8"))
    return {"datasets": {}}


def pick_session5_single_runs(current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in ["BiLSTM", "ST-GCN"]:
        sub = current[(current["benchmark"] == "IEMOCAP Session5") & (current["model_name"] == model)]
        rows.append(sub.iloc[0])
    out = pd.DataFrame(rows).copy()
    out["selection"] = "single_run_baseline"
    return out


def build_summary_tables(data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    current = data["current"]
    repeated_mean_std = data["repeated_mean_std"].copy()

    kinematic = current[
        (current["benchmark"] == "Kinematic Actors Emotions")
        & (current["model_name"].isin(["BiLSTM", "ST-GCN", "AGCN", "CTR-GCN"]))
    ].copy()
    kinematic = kinematic[["benchmark", "model_name", "role", "eval_acc", "eval_macro_f1", "eval_uar"]]
    kinematic["selection"] = "current_best_per_backbone"

    session5_single = pick_session5_single_runs(current)[
        ["benchmark", "model_name", "role", "eval_acc", "eval_macro_f1", "eval_uar", "selection"]
    ]

    repeated_mean_std["benchmark"] = "IEMOCAP Session5"
    repeated_mean_std["role"] = "repeated_seed_5"
    repeated_mean_std["selection"] = "mean_std_main"
    repeated_mean_std = repeated_mean_std.rename(
        columns={
            "eval_acc_mean": "eval_acc",
            "eval_macro_f1_mean": "eval_macro_f1",
            "eval_uar_mean": "eval_uar",
        }
    )
    repeated_mean_std = repeated_mean_std[
        [
            "benchmark",
            "model_name",
            "role",
            "eval_acc",
            "eval_macro_f1",
            "eval_uar",
            "eval_acc_std",
            "eval_macro_f1_std",
            "eval_uar_std",
            "selection",
        ]
    ]

    session5_main = pd.concat([session5_single, repeated_mean_std], ignore_index=True, sort=False)
    return {
        "kinematic": kinematic,
        "session5_main": session5_main,
        "repeated_mean_std": repeated_mean_std,
        "repeated_all": data["repeated_all"].copy(),
        "bodypart": data["bodypart"].copy(),
        "bodypart_repeated": data["bodypart_repeated"].copy(),
        "warmstart": data["warmstart"].copy(),
    }


def export_summary_csv(tables: Dict[str, pd.DataFrame]) -> Path:
    summary_rows = []
    for _, row in tables["kinematic"].iterrows():
        summary_rows.append(
            {
                "benchmark": row["benchmark"],
                "model": row["model_name"],
                "setting": "single_run",
                "role": row["role"],
                "acc": row["eval_acc"],
                "f1": row["eval_macro_f1"],
                "uar": row["eval_uar"],
                "acc_std": np.nan,
                "f1_std": np.nan,
                "uar_std": np.nan,
            }
        )
    for _, row in tables["session5_main"].iterrows():
        summary_rows.append(
            {
                "benchmark": row["benchmark"],
                "model": row["model_name"],
                "setting": row["selection"],
                "role": row["role"],
                "acc": row["eval_acc"],
                "f1": row["eval_macro_f1"],
                "uar": row["eval_uar"],
                "acc_std": row.get("eval_acc_std"),
                "f1_std": row.get("eval_macro_f1_std"),
                "uar_std": row.get("eval_uar_std"),
            }
        )
    if not tables["warmstart"].empty:
        for _, row in tables["warmstart"].iterrows():
            summary_rows.append(
                {
                    "benchmark": "Pseudo-BEAT warm-start dry-run",
                    "model": row["model"],
                    "setting": row["setting"],
                    "role": "technical_validation",
                    "acc": row["val_acc"],
                    "f1": row["val_macro_f1"],
                    "uar": row["val_uar"],
                    "acc_std": np.nan,
                    "f1_std": np.nan,
                    "uar_std": np.nan,
                }
            )
    out_path = OUT_DIR / "pose_selection_summary.csv"
    pd.DataFrame(summary_rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


def build_kinematic_chart(df: pd.DataFrame, out_path: Path) -> None:
    order = ["BiLSTM", "ST-GCN", "AGCN", "CTR-GCN"]
    plot_df = df.set_index("model_name").loc[order].reset_index()
    labels = [MODEL_LABELS[m] for m in plot_df["model_name"]]
    x = np.arange(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.bar(x - width, plot_df["eval_acc"], width=width, label="ACC", color="#2E86AB")
    ax.bar(x, plot_df["eval_macro_f1"], width=width, label="F1", color="#F18F01")
    ax.bar(x + width, plot_df["eval_uar"], width=width, label="UAR", color="#6C9A8B")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10, ha="right")
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Score")
    ax.set_title("Kinematic Actors Emotions: 单次正式短轮次结果")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_session5_chart(df: pd.DataFrame, out_path: Path) -> None:
    order = ["BiLSTM", "ST-GCN", "AGCN", "CTR-GCN"]
    plot_df = df.set_index("model_name").loc[order].reset_index()
    labels = [MODEL_LABELS[m] for m in plot_df["model_name"]]
    x = np.arange(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10.8, 5.9))
    acc = plot_df["eval_acc"].to_numpy()
    f1 = plot_df["eval_macro_f1"].to_numpy()
    uar = plot_df["eval_uar"].to_numpy()
    acc_std = np.nan_to_num(plot_df.get("eval_acc_std", pd.Series([np.nan] * len(plot_df))).to_numpy(), nan=0.0)
    f1_std = np.nan_to_num(plot_df.get("eval_macro_f1_std", pd.Series([np.nan] * len(plot_df))).to_numpy(), nan=0.0)
    uar_std = np.nan_to_num(plot_df.get("eval_uar_std", pd.Series([np.nan] * len(plot_df))).to_numpy(), nan=0.0)
    ax.bar(x - width, acc, width=width, yerr=acc_std, capsize=4, label="ACC", color="#2E86AB")
    ax.bar(x, f1, width=width, yerr=f1_std, capsize=4, label="F1", color="#F18F01")
    ax.bar(x + width, uar, width=width, yerr=uar_std, capsize=4, label="UAR", color="#6C9A8B")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10, ha="right")
    ax.set_ylim(0, 0.7)
    ax.set_ylabel("Score")
    ax.set_title("IEMOCAP Session5: 当前主比较口径（AGCN / CTR-GCN 为 5 seed 均值±标准差）")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_stability_chart(df: pd.DataFrame, out_path: Path) -> None:
    plot_df = df.copy()
    x = np.arange(len(plot_df))
    width = 0.24
    fig, ax = plt.subplots(figsize=(7.2, 5.3))
    ax.bar(x - width, plot_df["eval_acc"], width=width, yerr=plot_df["eval_acc_std"], capsize=5, label="ACC", color="#2E86AB")
    ax.bar(x, plot_df["eval_macro_f1"], width=width, yerr=plot_df["eval_macro_f1_std"], capsize=5, label="F1", color="#F18F01")
    ax.bar(x + width, plot_df["eval_uar"], width=width, yerr=plot_df["eval_uar_std"], capsize=5, label="UAR", color="#6C9A8B")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in plot_df["model_name"]])
    ax.set_ylim(0, 0.65)
    ax.set_ylabel("Mean ± Std")
    ax.set_title("Session5 Repeated-Seed Stability")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_per_seed_chart(df: pd.DataFrame, out_path: Path) -> None:
    plot_df = df.copy()
    plot_df["model"] = plot_df["model_name"].str.replace(r"-seed\d+$", "", regex=True)
    plot_df["seed"] = plot_df["model_name"].str.extract(r"seed(\d+)$").astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2), sharex=True)
    metrics = [("accuracy", "ACC"), ("macro_f1", "F1"), ("uar", "UAR")]
    colors = {"AGCN": "#F18F01", "CTR-GCN": "#2E86AB"}
    for ax, (metric, title) in zip(axes, metrics):
        for model in ["AGCN", "CTR-GCN"]:
            sub = plot_df[plot_df["model"] == model].sort_values("seed")
            value_col = {
                "accuracy": "eval_acc",
                "macro_f1": "eval_macro_f1",
                "uar": "eval_uar",
            }[metric]
            ax.plot(sub["seed"], sub[value_col], marker="o", label=MODEL_LABELS[model], color=colors[model])
        ax.set_title(title)
        ax.grid(alpha=0.25, linestyle="--")
    axes[0].set_ylabel("Score")
    axes[1].set_xlabel("Seed")
    axes[0].legend(fontsize=9)
    fig.suptitle("Session5 Repeated-Seed Per-Run Trends", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_bodypart_chart(df: pd.DataFrame, out_path: Path) -> None:
    order = ["shared21_full", "upper_body", "upper_body_no_hands", "torso_arms", "no_head"]
    plot_df = df.set_index("subset_name").loc[order].reset_index()
    labels = plot_df["pretty_name"].tolist()
    x = np.arange(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    ax.bar(x - width, plot_df["val_acc"], width=width, label="ACC", color="#2E86AB")
    ax.bar(x, plot_df["val_f1"], width=width, label="F1", color="#F18F01")
    ax.bar(x + width, plot_df["val_uar"], width=width, label="UAR", color="#6C9A8B")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10, ha="right")
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("Best val score")
    ax.set_title("Session5 Body-Part Ablation (ST-GCN, 10 epoch, best by val UAR)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_charts(tables: Dict[str, pd.DataFrame]) -> Dict[str, Path]:
    paths = {
        "kinematic": OUT_DIR / "pose_kinematic_scores.png",
        "session5": OUT_DIR / "pose_session5_scores.png",
        "stability": OUT_DIR / "pose_session5_stability.png",
        "per_seed": OUT_DIR / "pose_session5_per_seed.png",
        "bodypart": OUT_DIR / "pose_session5_bodypart_ablation.png",
    }
    build_kinematic_chart(tables["kinematic"], paths["kinematic"])
    build_session5_chart(tables["session5_main"], paths["session5"])
    build_stability_chart(tables["repeated_mean_std"], paths["stability"])
    build_per_seed_chart(tables["repeated_all"], paths["per_seed"])
    if not tables["bodypart"].empty:
        build_bodypart_chart(tables["bodypart"], paths["bodypart"])
    return paths


def build_markdown(summary_csv: Path, charts: Dict[str, Path], tables: Dict[str, pd.DataFrame]) -> Path:
    repeated = tables["repeated_mean_std"].set_index("model_name")
    agcn_repeated = repeated.loc["AGCN"]
    ctr_repeated = repeated.loc["CTR-GCN"]
    bodypart_text = ""
    bodypart_chart_line = ""
    warmstart_text = ""
    if not tables["bodypart"].empty:
        bodypart = tables["bodypart"]
        best_uar = bodypart.sort_values("val_uar", ascending=False).iloc[0]
        best_acc = bodypart.sort_values("val_acc", ascending=False).iloc[0]
        repeated_note = ""
        if not tables["bodypart_repeated"].empty:
            rep = tables["bodypart_repeated"].set_index("subset_name")
            if "upper_body" in rep.index and "torso_arms" in rep.index:
                upper = rep.loc["upper_body"]
                torso = rep.loc["torso_arms"]
                no_hands = rep.loc["upper_body_no_hands"] if "upper_body_no_hands" in rep.index else None
                hand_note = ""
                if no_hands is not None:
                    hand_note = (
                        f"\n  - `Upper no hands`：`ACC mean {no_hands['val_acc_mean']:.4f} ± {no_hands['val_acc_std']:.4f}` "
                        f"/ `UAR mean {no_hands['val_uar_mean']:.4f} ± {no_hands['val_uar_std']:.4f}`"
                    )
                full = rep.loc["shared21_full"] if "shared21_full" in rep.index else None
                no_head = rep.loc["no_head"] if "no_head" in rep.index else None
                head_note = ""
                if full is not None and no_head is not None:
                    head_note = (
                        f"\n  - `Full shared21`：`UAR mean {full['val_uar_mean']:.4f} ± {full['val_uar_std']:.4f}`"
                        f"\n  - `No head`：`UAR mean {no_head['val_uar_mean']:.4f} ± {no_head['val_uar_std']:.4f}`"
                    )
                repeated_note = f"""
- `{int(upper['num_runs'])} run` 复核后：
  - `Upper body`：`ACC mean {upper['val_acc_mean']:.4f} ± {upper['val_acc_std']:.4f}` / `UAR mean {upper['val_uar_mean']:.4f} ± {upper['val_uar_std']:.4f}`
  - `Torso + arms`：`ACC mean {torso['val_acc_mean']:.4f} ± {torso['val_acc_std']:.4f}` / `UAR mean {torso['val_uar_mean']:.4f} ± {torso['val_uar_std']:.4f}`
{hand_note}
{head_note}
"""
        bodypart_text = f"""
## Session5 body-part ablation（首轮 ST-GCN）

- `best UAR`：`{best_uar['pretty_name']}`，`UAR {best_uar['val_uar']:.4f}`
- `best ACC / F1`：`{best_acc['pretty_name']}`，`ACC {best_acc['val_acc']:.4f}` / `F1 {best_acc['val_f1']:.4f}`
- 当前初步信号：
  - 相比 `Full shared21`，收敛到上半身相关子集后，指标有明显变化，说明下半身并不是当前主线的主要信息源。
  - `No head` 明显最差，说明当前粗粒度头部姿态仍有贡献。
  - `Torso + arms` 的 `ACC / F1` 当前最好，而 `Upper body` 的 `UAR` 更高，后续需要 repeated-seed 进一步复核。
{repeated_note}
"""
        bodypart_chart_line = f"- 图 5：`{charts['bodypart']}`"
    if not tables["warmstart"].empty:
        warm = tables["warmstart"].copy()
        agcn_warm = warm[warm["model"] == "AGCN"].set_index("setting") if (warm["model"] == "AGCN").any() else None
        ctrgcn_warm = warm[warm["model"] == "CTR-GCN"].set_index("setting") if (warm["model"] == "CTR-GCN").any() else None
        warm_lines = []
        if agcn_warm is not None and "warm_minus_scratch" in agcn_warm.index:
            row = agcn_warm.loc["warm_minus_scratch"]
            warm_lines.append(
                f"- `AGCN` dry-run：`warm_minus_scratch = ACC {float(row['val_acc']):.6f} / F1 {float(row['val_macro_f1']):.6f} / UAR {float(row['val_uar']):.6f}`"
            )
        if ctrgcn_warm is not None and "warm_minus_scratch" in ctrgcn_warm.index:
            row = ctrgcn_warm.loc["warm_minus_scratch"]
            warm_lines.append(
                f"- `CTR-GCN` dry-run：`warm_minus_scratch = ACC {float(row['val_acc']):.6f} / F1 {float(row['val_macro_f1']):.6f} / UAR {float(row['val_uar']):.6f}`"
            )
        warmstart_text = """
## 阶段三 warm-start dry-run（技术验证）

- 这部分不是正式 `BEAT` 迁移结果，而是用 pseudo-`BEAT` 小样本验证阶段三主流程已经可跑。
- 两个 backbone 都已完成：
  - `source pretrain`
  - `target scratch`
  - `target warm-start`
""" + "\n".join(warm_lines) + """

- 当前可用结论：
  - `AGCN` 的 dry-run 没有显示出增益；
  - `CTR-GCN` 的 dry-run 在 quick validation 子集上出现了正向增益；
  - 这只能说明两个 backbone 对 warm-start 的敏感性可能不同，不能替代真实 `BEAT` 正式实验。
"""
    md = f"""# 姿态模态阶段性统一汇报摘要

## 当前口径

- 主 benchmark：`IEMOCAP Session5`
- 补充 benchmark：`Kinematic Actors Emotions`
- 当前正式比较 backbone：`BiLSTM`、`ST-GCN`、`2s-AGCN / AAGCN`、`CTR-GCN`
- 阶段三定位：`BEAT warm-start`，不与当前主表混排

## 当前最关键结论

- `Kinematic` 上当前仍是 `ST-GCN` 最强，说明在干净、理想化骨架数据上，现有主基线并没有被新 backbone 稳定超过。
- `Session5` 上如果只看单次最好分，`CTR-GCN` 更容易冲高；但进入 `5 seed` 后，`AGCN` 的平均 `F1 / UAR` 更高，而且波动更小。
- 按“主 benchmark 优先 + 均值 + 稳定性”选型，当前姿态模态的暂时主推荐候选是 `AGCN`，而 `ST-GCN` 仍保留为工程连续性最好的稳定基线。

## Session5 repeated-seed（5 seed）

- `AGCN`：`ACC {agcn_repeated['eval_acc']:.4f} ± {agcn_repeated['eval_acc_std']:.4f}` / `F1 {agcn_repeated['eval_macro_f1']:.4f} ± {agcn_repeated['eval_macro_f1_std']:.4f}` / `UAR {agcn_repeated['eval_uar']:.4f} ± {agcn_repeated['eval_uar_std']:.4f}`
- `CTR-GCN`：`ACC {ctr_repeated['eval_acc']:.4f} ± {ctr_repeated['eval_acc_std']:.4f}` / `F1 {ctr_repeated['eval_macro_f1']:.4f} ± {ctr_repeated['eval_macro_f1_std']:.4f}` / `UAR {ctr_repeated['eval_uar']:.4f} ± {ctr_repeated['eval_uar_std']:.4f}`
{bodypart_text}
{warmstart_text}

## 产物

- 汇总表：`{summary_csv}`
- 图 1：`{charts['kinematic']}`
- 图 2：`{charts['session5']}`
- 图 3：`{charts['stability']}`
- 图 4：`{charts['per_seed']}`
{bodypart_chart_line}
- 阶段三状态：`{WARMSTART_STAGE3_MD}`
- 外部迁移数据检查：`{EXTERNAL_TRANSFER_READINESS_MD}`
- 总目标状态：`{GOAL_STATUS_MD}`

## 下一步

1. 若 `BEAT` 数据就绪，优先做真实 `AGCN from scratch vs AGCN warm-start`，再复核 `CTR-GCN`。
2. 若短期先做汇报，则以 `Session5 + 5 seed` 作为姿态模态主证据，`Kinematic` 作为补充佐证，`warm-start dry-run` 只作为阶段三技术验证附加说明。
"""
    out_path = OUT_DIR / "pose_selection_summary.md"
    out_path.write_text(md, encoding="utf-8")
    return out_path


def build_docx(summary_csv: Path, charts: Dict[str, Path], tables: Dict[str, pd.DataFrame]) -> Path:
    doc = Document()
    setup_doc_style(doc)
    readiness = load_readiness_status()

    title = doc.add_heading("姿态情绪识别模型阶段性比较与主线建议", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in title.runs:
        run.font.size = Pt(18)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = sub.add_run("—— 基于 IEMOCAP Session5 与 Kinematic Actors Emotions 的 shared21 姿态主线阶段性汇报")
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(90, 90, 90)
    doc.add_paragraph()

    doc.add_paragraph(
        "本报告的目标不是寻找一批现成的“姿态情绪分类器”直接横评，而是在当前项目已有 "
        "MediaPipe Pose、shared21、BiLSTM、ST-GCN 与既有实验结果的基础上，判断姿态模态下一步最值得保留和升级的主线。"
    )

    doc.add_heading("1. 工程定位与当前口径", level=1)
    for item in [
        "最终应用场景是聊天、对话、问诊等真实交互环境中的辅助非语言情绪识别。",
        "姿态模态不与文本、语音完全同口径：当前优先保证研究有效性和现有链路连续性。",
        "主 benchmark 采用 IEMOCAP Session5；Kinematic Actors Emotions 用于补充 backbone 本体能力判断。",
        "BEAT 仅作为阶段三迁移 / warm-start 数据源，不与当前主表结果直接混排。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("2. 候选模型与来源", level=1)
    add_table(doc, ["对象", "来源团队/定位", "来源网址或说明"], MODEL_SOURCES)

    doc.add_heading("3. 数据集设计", level=1)
    add_table(doc, ["数据集", "角色", "来源网址", "当前用途说明"], DATASET_ROWS)
    doc.add_paragraph(
        "这里不把 EmotionTalk 直接当姿态主 benchmark，是因为姿态链路需要额外经历视频到关键点再到骨架序列的转换，"
        "而你当前在 Session5 和 Kinematic 上已经具备现成骨架、代码和基线结果。"
    )

    doc.add_heading("4. 当前主结果", level=1)
    doc.add_heading("4.1 Kinematic Actors Emotions（补充 benchmark）", level=2)
    kin_rows = []
    for _, row in tables["kinematic"].iterrows():
        kin_rows.append(
            [
                MODEL_LABELS[row["model_name"]],
                fmt(row["eval_acc"]),
                fmt(row["eval_macro_f1"]),
                fmt(row["eval_uar"]),
                row["role"],
            ]
        )
    add_table(doc, ["模型", "ACC", "F1", "UAR", "结果角色"], kin_rows)
    doc.add_picture(str(charts["kinematic"]), width=Inches(6.3))
    doc.add_paragraph(
        "这一组结果说明：在干净、理想化的骨架数据上，当前仍然是 ST-GCN 最强，"
        "新 backbone 至少在首轮短轮次里还没有稳定超过它。"
    )

    doc.add_heading("4.2 IEMOCAP Session5（主 benchmark）", level=2)
    s5_rows = []
    for _, row in tables["session5_main"].iterrows():
        model = row["model_name"]
        s5_rows.append(
            [
                MODEL_LABELS[model],
                fmt(row["eval_acc"]),
                fmt(row["eval_macro_f1"]),
                fmt(row["eval_uar"]),
                "-" if pd.isna(row.get("eval_acc_std")) else fmt(row["eval_acc_std"]),
                "-" if pd.isna(row.get("eval_macro_f1_std")) else fmt(row["eval_macro_f1_std"]),
                "-" if pd.isna(row.get("eval_uar_std")) else fmt(row["eval_uar_std"]),
                row["role"],
            ]
        )
    add_table(doc, ["模型", "ACC", "F1", "UAR", "ACC std", "F1 std", "UAR std", "结果角色"], s5_rows)
    doc.add_picture(str(charts["session5"]), width=Inches(6.3))
    doc.add_picture(str(charts["stability"]), width=Inches(5.6))
    doc.add_picture(str(charts["per_seed"]), width=Inches(6.3))
    doc.add_paragraph(
        "Session5 是当前姿态模态最重要的证据。这里保留 BiLSTM 和 ST-GCN 的现有单次主基线，"
        "并用 5 seed repeated-seed 结果评估 AGCN 和 CTR-GCN 的均值与波动。"
    )
    if not tables["bodypart"].empty:
        doc.add_heading("4.3 Session5 首轮 body-part ablation", level=2)
        body_rows = []
        for _, row in tables["bodypart"].iterrows():
            body_rows.append(
                [
                    row["pretty_name"],
                    str(int(row["best_epoch"])),
                    fmt(row["val_acc"]),
                    fmt(row["val_f1"]),
                    fmt(row["val_uar"]),
                ]
            )
        add_table(doc, ["子集", "best epoch", "ACC", "F1", "UAR"], body_rows)
        doc.add_picture(str(charts["bodypart"]), width=Inches(6.3))
        doc.add_paragraph(
            "这批结果还只是首轮 ST-GCN 短轮次消融，但已经给出三个可用信号："
            "一是下半身很可能不是当前对话场景姿态主线的主要信息源；"
            "二是去掉头部后整体下降明显，说明头部粗粒度姿态仍有贡献；"
            "三是 torso+arms 与 upper-body 两种子集值得进入 repeated-seed 复核。"
        )
        if not tables["bodypart_repeated"].empty:
            rep = tables["bodypart_repeated"].set_index("subset_name")
            if "upper_body" in rep.index and "torso_arms" in rep.index:
                upper = rep.loc["upper_body"]
                torso = rep.loc["torso_arms"]
                no_hands = rep.loc["upper_body_no_hands"] if "upper_body_no_hands" in rep.index else None
                full = rep.loc["shared21_full"] if "shared21_full" in rep.index else None
                no_head = rep.loc["no_head"] if "no_head" in rep.index else None
                tail = "这说明首轮 body-part 结果不是完全偶然，而且 torso+arms 在当前 5 run 下的综合表现更稳。"
                if no_hands is not None:
                    tail = (
                        "这说明首轮 body-part 结果不是完全偶然。"
                        f"Upper no hands 的 ACC 均值为 {no_hands['val_acc_mean']:.4f} ± {no_hands['val_acc_std']:.4f}，"
                        f"UAR 均值为 {no_hands['val_uar_mean']:.4f} ± {no_hands['val_uar_std']:.4f}；"
                        "在当前设定下，手部末端并没有表现出稳定正增益，torso+arms 与 upper-no-hands 反而更强。"
                    )
                if full is not None and no_head is not None:
                    tail += (
                        f"同时，Full shared21 的 UAR 均值为 {full['val_uar_mean']:.4f} ± {full['val_uar_std']:.4f}，"
                        f"No head 的 UAR 均值为 {no_head['val_uar_mean']:.4f} ± {no_head['val_uar_std']:.4f}；"
                        "去掉头部后整体更差，说明当前粗粒度头部姿态仍然有贡献。"
                    )
                doc.add_paragraph(
                    f"目前已对 upper_body 与 torso_arms 做了 {int(upper['num_runs'])} run 复核。"
                    f"Upper body 的 ACC 均值为 {upper['val_acc_mean']:.4f} ± {upper['val_acc_std']:.4f}，"
                    f"UAR 均值为 {upper['val_uar_mean']:.4f} ± {upper['val_uar_std']:.4f}；"
                    f"Torso + arms 的 ACC 均值为 {torso['val_acc_mean']:.4f} ± {torso['val_acc_std']:.4f}，"
                    f"UAR 均值为 {torso['val_uar_mean']:.4f} ± {torso['val_uar_std']:.4f}。"
                    + tail
                )

    if not tables["warmstart"].empty:
        doc.add_heading("4.4 阶段三 warm-start dry-run（技术验证）", level=2)
        warm_rows = []
        for _, row in tables["warmstart"].iterrows():
            warm_rows.append(
                [
                    row["model"],
                    row["setting"],
                    row["best_epoch"] if str(row["best_epoch"]).strip() else "-",
                    row["val_acc"],
                    row["val_macro_f1"],
                    row["val_uar"],
                ]
            )
        add_table(doc, ["模型", "setting", "best epoch", "ACC", "F1", "UAR"], warm_rows)
        doc.add_paragraph(
            "这里的 warm-start dry-run 不是正式 BEAT 迁移结论，而是阶段三代码链路的技术验证："
            "使用 pseudo-BEAT 小样本源域，验证 source pretrain、target scratch、target warm-start 三段都能真实跑通。"
        )
        if WARMSTART_STAGE3_CHART.exists():
            doc.add_picture(str(WARMSTART_STAGE3_CHART), width=Inches(5.8))
        doc.add_paragraph(
            "当前现象是：AGCN 在 tiny pseudo-source 下未显示出增益，而 CTR-GCN 在 quick validation 子集上出现了正向 warm-start 增益。"
            "这只能作为 backbone 迁移敏感性的提示，不能替代真实 BEAT 正式实验。"
        )

    doc.add_heading("5. 当前阶段性判断", level=1)
    for item in [
        "如果只看单次最高 ACC，CTR-GCN 更容易冲高；但这一点在 repeated-seed 后不够稳定。",
        "AGCN 的平均 F1 和平均 UAR 高于 CTR-GCN，而且标准差更小，说明在主 benchmark 上更稳。",
        "按“主 benchmark 优先 + 均值 + 稳定性”选型，当前姿态模态的暂时主推荐候选应为 AGCN。",
        "ST-GCN 仍保留为工程连续性最好的稳定基线，因为它在 Kinematic 上仍然最强，且与你现有链路耦合最紧。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("6. 已完成与未完成", level=1)
    add_table(
        doc,
        ["事项", "状态", "说明"],
        [
            ["shared21 主线整理与统一主表", "已完成", "已有基线和统一汇总表。"],
            ["AGCN / CTR-GCN 本地训练入口", "已完成", "已支持 shared21 与 init-checkpoint。"],
            ["Session5 repeated-seed（5 seed）", "已完成", "当前主结论基于该结果。"],
            ["BEAT warm-start 代码脚手架", "已完成", "已完成双 backbone dry-run 技术验证。"],
            ["BEAT / iMiGUE 本地就绪检查", "已完成", "已输出 external_transfer_readiness.md / json。"],
            ["姿态总目标状态汇总", "已完成", "已输出 pose_goal_status.md / json，便于后续接手与审计。"],
            ["BEAT 真实 warm-start 实验", "未完成", "待数据就绪后进入阶段三。"],
        ],
    )
    beat_status = readiness.get("datasets", {}).get("BEAT", {}).get("status", "unknown")
    imigue_status = readiness.get("datasets", {}).get("iMiGUE", {}).get("status", "unknown")
    doc.add_paragraph(
        f"当前本地外部迁移数据检查结果为：BEAT = {beat_status}，iMiGUE = {imigue_status}。"
        "这说明阶段三当前缺的是外部原始数据本身，而不是 shared21 转换、warm-start 或汇总脚本。"
    )

    doc.add_heading("7. 当前建议的下一步", level=1)
    for item in [
        "若要继续实验，优先执行 AGCN 的 BEAT warm-start，再与 from-scratch 直接对照。",
        "若近期以汇报为主，则当前可直接采用本报告和 pose_selection_summary.csv 作为姿态模态阶段性材料。",
        f"当前汇总表位于：{summary_csv}",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    out_path = OUT_DIR / "姿态情绪识别模型阶段性比较与主线建议.docx"
    doc.save(str(out_path))
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    tables = build_summary_tables(data)
    summary_csv = export_summary_csv(tables)
    charts = build_charts(tables)
    build_markdown(summary_csv, charts, tables)
    out_docx = build_docx(summary_csv, charts, tables)
    print(f"[DONE] summary csv: {summary_csv}")
    print(f"[DONE] docx: {out_docx}")


if __name__ == "__main__":
    main()
