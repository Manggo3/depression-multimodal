"""Generate evidence-aligned charts for the V4 multimodal model report."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "blue_light": "#D9EAF7",
    "green": "#8BCF8B",
    "green_light": "#DDF3DE",
    "red": "#B64342",
    "red_light": "#F6CFCB",
    "neutral": "#A7A9AC",
    "neutral_light": "#EEF1F4",
    "gold": "#E5A800",
    "gold_light": "#FFF3CD",
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "docs" / "v4" / "charts",
        help="Directory for PNG and PDF figures.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Mapping[str, object]:
    """Load a UTF-8 JSON file."""
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[Dict[str, str]]:
    """Load a UTF-8 CSV file as dictionaries."""
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def find_row(rows: Iterable[Mapping[str, str]], **criteria: str) -> Mapping[str, str]:
    """Return the unique row matching all supplied criteria."""
    matches = [row for row in rows if all(row.get(key) == value for key, value in criteria.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {criteria}, found {len(matches)}")
    return matches[0]


def apply_publication_style() -> None:
    """Apply a restrained, print-safe academic plotting style."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
            "font.size": 11,
            "axes.linewidth": 1.2,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig: plt.Figure, output_base: Path) -> None:
    """Save one figure as high-resolution PNG and vector PDF."""
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.8)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOGGER.info("Saved %s.[png|pdf]", output_base)


def annotate_bars(ax: plt.Axes, bars: Sequence[plt.Rectangle]) -> None:
    """Place percentage labels above bars."""
    for bar in bars:
        value = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value * 100:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def annotate_horizontal_bars(ax: plt.Axes, bars: Sequence[plt.Rectangle]) -> None:
    """Place decimal labels at the end of horizontal bars."""
    for bar in bars:
        value = float(bar.get_width())
        ax.text(
            value + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            ha="left",
            va="center",
            fontsize=8,
        )


def draw_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text_value: str,
    *,
    facecolor: str,
    edgecolor: str = "#4D4D4D",
    fontsize: float = 11,
    bold: bool = False,
) -> None:
    """Draw a reusable rounded information box."""
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.2,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text_value,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        linespacing=1.35,
    )


def draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = "#4D4D4D",
    linewidth: float = 1.7,
) -> None:
    """Draw a clean directional arrow."""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=14,
        color=color,
        linewidth=linewidth,
        connectionstyle="arc3,rad=0.0",
    )
    ax.add_patch(arrow)


def build_system_role_diagram(out_dir: Path) -> None:
    """Explain how the benchmark connects to the consultation system."""
    fig, ax = plt.subplots(figsize=(11.4, 5.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.set_title("四模态情绪识别在问诊辅助系统中的位置", pad=14, fontsize=16)

    modality_specs = [
        (0.04, "文本\n语义与情感极性", PALETTE["blue_light"]),
        (0.27, "语音\n韵律与情绪强度", PALETTE["green_light"]),
        (0.50, "面部表情\n可见情绪线索", PALETTE["gold_light"]),
        (0.73, "身体姿态\n非言语动作线索", PALETTE["red_light"]),
    ]
    for x, label, color in modality_specs:
        draw_box(ax, (x, 0.71), 0.19, 0.16, label, facecolor=color, bold=True)
        draw_arrow(ax, (x + 0.095, 0.70), (0.48, 0.54), color=PALETTE["blue_secondary"])

    draw_box(
        ax,
        (0.34, 0.38),
        0.28,
        0.16,
        "四模态情绪识别与质量控制\n（本报告评测范围）",
        facecolor=PALETTE["blue_light"],
        edgecolor=PALETTE["blue_main"],
        bold=True,
    )
    draw_arrow(ax, (0.62, 0.46), (0.70, 0.46), color=PALETTE["blue_main"], linewidth=2.2)
    draw_box(
        ax,
        (0.71, 0.38),
        0.22,
        0.16,
        "置信度校准、时序聚合\n与多模态融合",
        facecolor=PALETTE["green_light"],
        edgecolor="#4E8A55",
        bold=True,
    )
    draw_arrow(ax, (0.82, 0.37), (0.82, 0.26), color="#4E8A55", linewidth=2.2)
    draw_box(
        ax,
        (0.68, 0.09),
        0.28,
        0.15,
        "问诊过程中的情绪摘要、\n风险提示输入与人工复核依据",
        facecolor=PALETTE["neutral_light"],
        bold=True,
    )
    draw_box(
        ax,
        (0.07, 0.09),
        0.45,
        0.15,
        "边界：情绪识别结果不等于抑郁症诊断，\n不得替代量表、临床判断与专业评估",
        facecolor=PALETTE["red_light"],
        edgecolor=PALETTE["red"],
        bold=True,
    )
    save_figure(fig, out_dir / "v4_advisor_system_role")


def build_evaluation_workflow(out_dir: Path) -> None:
    """Show the evidence flow from candidates to deployment decisions."""
    fig, ax = plt.subplots(figsize=(12.0, 3.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.set_title("模型评测、优化验证与选型流程", pad=14, fontsize=16)
    steps = [
        "候选模型\n代表性与可部署性",
        "数据清单\n固定划分与标签统一",
        "同协议评测\nACC / F1 / UAR / Coverage",
        "误差与稳定性\n分类别 / 多seed / 跨域",
        "优化验证\n微调 / 迁移 / 消融",
        "分场景选型\n系统角色与准入门槛",
    ]
    colors = [
        PALETTE["neutral_light"],
        PALETTE["blue_light"],
        PALETTE["blue_light"],
        PALETTE["gold_light"],
        PALETTE["green_light"],
        PALETTE["red_light"],
    ]
    xs = np.linspace(0.025, 0.835, len(steps))
    for index, (x, label, color) in enumerate(zip(xs, steps, colors)):
        draw_box(ax, (float(x), 0.40), 0.14, 0.25, label, facecolor=color, fontsize=9.5, bold=True)
        if index < len(steps) - 1:
            draw_arrow(ax, (float(x) + 0.14, 0.525), (float(xs[index + 1]), 0.525))
    ax.text(
        0.5,
        0.18,
        "比较原则：只在数据集、标签空间、样本口径和评测层级一致时进行横向排名",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#4D4D4D",
    )
    save_figure(fig, out_dir / "v4_advisor_evaluation_workflow")


def build_selection_status_cards(out_dir: Path) -> None:
    """Summarize selection decisions without cross-protocol score ranking."""
    fig, ax = plt.subplots(figsize=(10.8, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.set_title("四模态当前选型与目标完成状态", pad=14, fontsize=16)
    cards = [
        ((0.05, 0.55), "TEXT", "Chinese-Emotion", "选型明确；需独立盲测", "Johnson同源高分需谨慎解释", PALETTE["green_light"]),
        ((0.53, 0.55), "AUDIO", "emotion2vec+ Large", "跨数据集最稳；80%未达标", "域内微调最高72.50%", PALETTE["gold_light"]),
        ((0.05, 0.12), "FACE", "标准：mo_thecreator_vit\n对话：HSEmotion B0", "标准91.28%；95%未达标", "标准图片与对话视频需双口径", PALETTE["gold_light"]),
        ((0.53, 0.12), "POSE", "Benchmark：AGCN\n迁移：CTR-GCN", "5-seed ACC 45.18%", "主要瓶颈是数据与任务适配", PALETTE["red_light"]),
    ]
    for (x, y), modality, model, status, note, color in cards:
        card = FancyBboxPatch(
            (x, y),
            0.42,
            0.31,
            boxstyle="round,pad=0.018,rounding_size=0.025",
            facecolor=color,
            edgecolor="#4D4D4D",
            linewidth=1.3,
        )
        ax.add_patch(card)
        ax.text(x + 0.025, y + 0.255, modality, ha="left", va="center", fontsize=12, fontweight="bold", color=PALETTE["blue_main"])
        ax.text(x + 0.025, y + 0.185, model, ha="left", va="center", fontsize=11, fontweight="bold", linespacing=1.25)
        ax.text(x + 0.025, y + 0.105, status, ha="left", va="center", fontsize=10.2)
        ax.text(x + 0.025, y + 0.045, note, ha="left", va="center", fontsize=9.2, color="#4D4D4D")
    save_figure(fig, out_dir / "v4_advisor_selection_status")


def text_model_rows(dataset: str) -> list[tuple[str, float, float]]:
    """Load authoritative text metrics from per-class result artifacts."""
    model_specs = [
        ("Chinese-Emotion", "chinese_emotion"),
        ("Erlangshen-110M", "erlangshen_110m"),
        ("Erlangshen-330M", "erlangshen_330m"),
        ("WJL110", "wjl110"),
        ("UER JD Binary", "uer_jd_binary"),
        ("UER Dianping", "uer_dianping"),
        ("UER JD Full", "uer_jd_full"),
    ]
    if dataset == "EmotionTalk":
        folder = PROJECT_ROOT / "experiments/per_class/text_full_v2"
        suffix = "_emotiontalk_3class_per_class.json"
    elif dataset == "Johnson Dialogue":
        folder = PROJECT_ROOT / "experiments/per_class/text_johnson"
        suffix = "_johnson_dialogue_3class_eval_per_class.json"
    else:
        raise ValueError(dataset)
    rows = []
    for display_name, slug in model_specs:
        overall = load_json(folder / f"{slug}{suffix}")["overall"]
        rows.append((display_name, float(overall["accuracy"]), float(overall["macro_f1"])))
    return rows


def plot_horizontal_comparison(
    ax: plt.Axes,
    rows: Sequence[tuple[str, float, float]],
    title: str,
    *,
    show_labels: bool = True,
) -> None:
    """Draw a print-safe horizontal Accuracy/Macro-F1 comparison."""
    labels = [row[0] for row in rows]
    accuracy = [row[1] for row in rows]
    macro_f1 = [row[2] for row in rows]
    y = np.arange(len(rows))
    height = 0.34
    bars_acc = ax.barh(
        y - height / 2,
        accuracy,
        height,
        label="Accuracy",
        color=PALETTE["blue_main"],
        edgecolor="black",
        linewidth=0.7,
    )
    bars_f1 = ax.barh(
        y + height / 2,
        macro_f1,
        height,
        label="Macro-F1",
        color=PALETTE["green"],
        edgecolor="black",
        linewidth=0.7,
        hatch="//",
    )
    annotate_horizontal_bars(ax, bars_acc)
    annotate_horizontal_bars(ax, bars_f1)
    ax.set_yticks(y, labels if show_labels else [])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("指标值")
    ax.set_title(title)


def build_text_comparison_chart(out_dir: Path) -> None:
    """Compare all seven text candidates on the two dialogue datasets."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.4), sharey=False)
    rows_et = text_model_rows("EmotionTalk")
    rows_jd = text_model_rows("Johnson Dialogue")
    plot_horizontal_comparison(axes[0], rows_et, "EmotionTalk（三分类）")
    plot_horizontal_comparison(axes[1], rows_jd, "Johnson Dialogue（三分类）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle("文本候选模型的同协议结果", fontsize=16, y=1.08)
    save_figure(fig, out_dir / "v4_advisor_text_comparison")


def build_audio_comparison_chart(out_dir: Path) -> None:
    """Compare zero-shot audio candidates on both local test sets."""
    rows = load_csv(PROJECT_ROOT / "experiments/audio/multidataset/multidataset_audio_benchmark_summary.csv")
    model_order = ["emotion2vec+ Large", "emotion2vec+ Base", "SenseVoice Small", "Wav2Vec2-SUPERB-ER"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), sharey=False)
    for ax, dataset in zip(axes, ("EmotionTalk", "CSEMOTIONS")):
        plot_rows = []
        coverages = []
        for model in model_order:
            row = find_row(rows, dataset=dataset, model=model)
            plot_rows.append((model, float(row["acc"]), float(row["f1"])))
            coverages.append(int(row["valid_preds"]) / int(row["total_samples"]))
        plot_horizontal_comparison(ax, plot_rows, dataset)
        for index, coverage in enumerate(coverages):
            if coverage < 0.9995:
                ax.text(1.02, index, f"覆盖{coverage:.1%}", ha="right", va="center", fontsize=7.5, color=PALETTE["red"])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle("语音免微调候选模型的双数据集结果", fontsize=16, y=1.08)
    save_figure(fig, out_dir / "v4_advisor_audio_comparison")


def build_face_domain_chart(out_dir: Path) -> None:
    """Contrast standard-image and dialogue-video face evaluation contexts."""
    summary = load_json(
        PROJECT_ROOT / "experiments/per_class/face_fer2013/face_per_class_summary_fer2013.json"
    )
    corrected = load_json(
        PROJECT_ROOT / "experiments/report_v4/face_fer2013_label_normalization_audit.json"
    )["overall"]
    trpakov = load_json(
        PROJECT_ROOT / "experiments/per_class/face_fer2013/trpakov_vit_fer2013_per_class.json"
    )["overall"]
    standard_rows = [
        ("mo_thecreator_vit", float(corrected["accuracy"]), float(corrected["macro_f1"])),
        ("abhilash88", float(summary["abhilash88"]["overall"]["accuracy"]), float(summary["abhilash88"]["overall"]["macro_f1"])),
        ("trpakov_vit", float(trpakov["accuracy"]), float(trpakov["macro_f1"])),
        ("ONNX ResNet18", float(summary["onnx_fer_resnet18"]["overall"]["accuracy"]), float(summary["onnx_fer_resnet18"]["overall"]["macro_f1"])),
    ]
    dialogue_csv = load_csv(PROJECT_ROOT / "experiments/face/emotiontalk_1f/face_benchmark_final.csv")
    display_names = {
        "onnx_fer_resnet18": "ONNX ResNet18",
        "hsemotion_b0": "HSEmotion B0",
        "hsemotion_b2": "HSEmotion B2",
    }
    dialogue_rows = [
        (display_names[row["model"]], float(row["acc_4"]), float(row["f1_4"]))
        for row in dialogue_csv
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.3))
    plot_horizontal_comparison(axes[0], standard_rows, "FER2013标准图片（七分类）")
    plot_horizontal_comparison(axes[1], dialogue_rows, "EmotionTalk对话视频（四分类）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle("面部模型必须区分标准图片与真实对话场景", fontsize=16, y=1.08)
    save_figure(fig, out_dir / "v4_advisor_face_domain_gap")


def build_pose_evidence_chart(out_dir: Path) -> None:
    """Combine pose stability, body-part ablation, and transfer evidence."""
    repeated = load_csv(
        PROJECT_ROOT / "experiments/pose/ablation/session5_repeated_seed_pilot/session5_repeated_seed_mean_std.csv"
    )
    body_parts = load_csv(
        PROJECT_ROOT / "experiments/pose/ablation/bodypart_ablation_repeated_seed/session5_bodypart_repeated_seed_mean_std.csv"
    )
    ctr = load_csv(
        PROJECT_ROOT / "experiments/pose/transfer/kinematic_real_ctrgcn_repeated/ctrgcn_transfer_repeated_seed_mean_std.csv"
    )
    agc = load_csv(
        PROJECT_ROOT / "experiments/pose/transfer/kinematic_real_agcn_repeated/agcn_transfer_repeated_seed_mean_std.csv"
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0))

    metrics = ["Accuracy", "Macro-F1", "UAR"]
    mean_keys = ["eval_acc_mean", "eval_macro_f1_mean", "eval_uar_mean"]
    std_keys = ["eval_acc_std", "eval_macro_f1_std", "eval_uar_std"]
    x = np.arange(3)
    width = 0.34
    for idx, model in enumerate(("AGCN", "CTR-GCN")):
        row = find_row(repeated, model_name=model)
        means = [float(row[key]) for key in mean_keys]
        stds = [float(row[key]) for key in std_keys]
        axes[0].bar(
            x + (idx - 0.5) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=model,
            color=PALETTE["blue_main"] if idx == 0 else PALETTE["red"],
            edgecolor="black",
            linewidth=0.7,
            hatch="" if idx == 0 else "//",
        )
    axes[0].set_xticks(x, metrics, rotation=15, ha="right")
    axes[0].set_ylim(0, 0.70)
    axes[0].set_title("A  主干模型5-seed稳定性")
    axes[0].legend(loc="upper left")
    axes[0].set_ylabel("均值 ± 标准差")

    ordered_parts = ["torso_arms", "upper_body_no_hands", "upper_body", "no_head", "shared21_full"]
    labels = ["Torso+arms", "Upper no hands", "Upper body", "No head", "Full shared21"]
    f1 = [float(find_row(body_parts, subset_name=name)["val_f1_mean"]) for name in ordered_parts]
    uar = [float(find_row(body_parts, subset_name=name)["val_uar_mean"]) for name in ordered_parts]
    y = np.arange(len(labels))
    bars_f1 = axes[1].barh(y - 0.17, f1, 0.34, label="Macro-F1", color=PALETTE["blue_secondary"], edgecolor="black", linewidth=0.7)
    bars_uar = axes[1].barh(y + 0.17, uar, 0.34, label="UAR", color=PALETTE["green"], edgecolor="black", linewidth=0.7, hatch="//")
    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 0.50)
    axes[1].set_title("B  身体部位消融")
    axes[1].legend(loc="lower right")
    annotate_horizontal_bars(axes[1], bars_f1)
    annotate_horizontal_bars(axes[1], bars_uar)

    transfer_specs = [
        ("CTR/UAR", find_row(ctr, selected_by="val_uar")),
        ("CTR/F1", find_row(ctr, selected_by="val_macro_f1")),
        ("AGCN/UAR", find_row(agc, selected_by="val_uar")),
        ("AGCN/F1", find_row(agc, selected_by="val_macro_f1")),
    ]
    tx = np.arange(len(transfer_specs))
    transfer_width = 0.23
    delta_specs = [
        ("ΔACC", "delta_acc_mean", PALETTE["blue_main"], ""),
        ("ΔF1", "delta_f1_mean", PALETTE["green"], "//"),
        ("ΔUAR", "delta_uar_mean", PALETTE["red"], ".."),
    ]
    for idx, (label, key, color, hatch) in enumerate(delta_specs):
        vals = [float(row[key]) for _, row in transfer_specs]
        axes[2].bar(tx + (idx - 1) * transfer_width, vals, transfer_width, label=label, color=color, edgecolor="black", linewidth=0.7, hatch=hatch)
    axes[2].axhline(0, color="#4D4D4D", linewidth=1.0)
    axes[2].set_xticks(tx, [label for label, _ in transfer_specs], rotation=15, ha="right")
    axes[2].set_ylim(-0.08, 0.13)
    axes[2].set_title("C  Kinematic迁移增量")
    axes[2].legend(loc="upper left", ncol=3, fontsize=8)
    axes[2].set_ylabel("warm-start − scratch")

    fig.suptitle("姿态模型：主干稳定性、有效身体区域与迁移方向", fontsize=16, y=1.03)
    save_figure(fig, out_dir / "v4_advisor_pose_evidence")


def build_integration_roles_diagram(out_dir: Path) -> None:
    """Show the proposed role of each modality in calibrated fusion."""
    fig, ax = plt.subplots(figsize=(11.2, 5.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.set_title("当前阶段的多模态协同建议", pad=14, fontsize=16)
    specs = [
        (0.05, 0.72, "Text\n核心语义信号", PALETTE["blue_light"], 2.8),
        (0.05, 0.51, "Audio\n核心补充信号", PALETTE["green_light"], 2.4),
        (0.05, 0.30, "Face\n低权重辅助", PALETTE["gold_light"], 1.5),
        (0.05, 0.09, "Pose\n低权重辅助", PALETTE["red_light"], 1.3),
    ]
    for x, y, label, color, linewidth in specs:
        draw_box(ax, (x, y), 0.23, 0.14, label, facecolor=color, bold=True)
        draw_arrow(ax, (x + 0.23, y + 0.07), (0.43, 0.49), color=PALETTE["blue_main"], linewidth=linewidth)
    draw_box(
        ax,
        (0.43, 0.36),
        0.26,
        0.25,
        "融合前必须完成\n标签统一｜置信度校准\n缺失模态处理｜时间聚合",
        facecolor=PALETTE["neutral_light"],
        edgecolor=PALETTE["blue_main"],
        bold=True,
    )
    draw_arrow(ax, (0.69, 0.49), (0.76, 0.49), color=PALETTE["blue_main"], linewidth=2.5)
    draw_box(
        ax,
        (0.77, 0.36),
        0.19,
        0.25,
        "输出\nturn级情绪摘要\n不确定性与质量标记\n供风险服务和人工复核",
        facecolor=PALETTE["green_light"],
        edgecolor="#4E8A55",
        fontsize=9.5,
        bold=True,
    )
    ax.text(
        0.55,
        0.18,
        "权重由冻结验证集学习或校准，不按各自数据集上的Accuracy手工设定",
        ha="center",
        va="center",
        fontsize=10,
        color=PALETTE["red"],
        fontweight="bold",
    )
    save_figure(fig, out_dir / "v4_advisor_integration_roles")


def build_primary_metric_chart(out_dir: Path) -> None:
    """Plot primary accuracy and Macro-F1 under each modality's own protocol."""
    text = load_json(
        PROJECT_ROOT
        / "experiments/per_class/text_johnson/chinese_emotion_johnson_dialogue_3class_eval_per_class.json"
    )["overall"]
    audio_rows = load_csv(
        PROJECT_ROOT / "experiments/audio/multidataset/multidataset_audio_benchmark_summary.csv"
    )
    audio = find_row(audio_rows, dataset="CSEMOTIONS", model="emotion2vec+ Large")
    face = load_json(
        PROJECT_ROOT / "experiments/report_v4/face_fer2013_label_normalization_audit.json"
    )["overall"]
    pose_rows = load_csv(
        PROJECT_ROOT
        / "experiments/pose/ablation/session5_repeated_seed_pilot/session5_repeated_seed_mean_std.csv"
    )
    pose = find_row(pose_rows, model_name="AGCN")

    modality_names = ["文本", "语音", "表情", "姿态"]
    accuracy = [
        float(text["accuracy"]),
        float(audio["acc"]),
        float(face["accuracy"]),
        float(pose["eval_acc_mean"]),
    ]
    macro_f1 = [
        float(text["macro_f1"]),
        float(audio["f1"]),
        float(face["macro_f1"]),
        float(pose["eval_macro_f1_mean"]),
    ]

    x = np.arange(len(modality_names))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    bars_acc = ax.bar(
        x - width / 2,
        accuracy,
        width,
        label="Accuracy",
        color=PALETTE["blue_main"],
        edgecolor="black",
        linewidth=0.8,
    )
    bars_f1 = ax.bar(
        x + width / 2,
        macro_f1,
        width,
        label="Macro-F1",
        color=PALETTE["green"],
        edgecolor="black",
        linewidth=0.8,
        hatch="//",
    )
    annotate_bars(ax, bars_acc)
    annotate_bars(ax, bars_f1)
    ax.set_xticks(x, modality_names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("指标值")
    ax.set_title("四模态主选模型在各自主协议下的指标")
    ax.legend(loc="upper right", ncol=2)
    ax.text(
        0.5,
        -0.20,
        "注：数据集与标签空间不同，本图仅展示各自主协议量级，不构成跨模态公平排名。",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        color="#4D4D4D",
    )
    save_figure(fig, out_dir / "v4_primary_metrics")


def build_audio_finetune_chart(out_dir: Path) -> None:
    """Compare Wav2Vec2-SUPERB-ER before and after EmotionTalk fine-tuning."""
    zero_shot_rows = load_csv(
        PROJECT_ROOT / "experiments/audio/multidataset/multidataset_audio_benchmark_summary.csv"
    )
    zero_et = find_row(zero_shot_rows, dataset="EmotionTalk", model="Wav2Vec2-SUPERB-ER")
    zero_cs = find_row(zero_shot_rows, dataset="CSEMOTIONS", model="Wav2Vec2-SUPERB-ER")
    fine_et = load_csv(
        PROJECT_ROOT
        / "experiments/audio_finetune/emotiontalk_superb_cuda_full/eval_emotiontalk/metrics.csv"
    )[0]
    fine_cs = load_csv(
        PROJECT_ROOT
        / "experiments/audio_finetune/emotiontalk_superb_cuda_full/eval_csemotions/metrics.csv"
    )[0]

    groups = ["EmotionTalk ACC", "EmotionTalk F1", "CSEMOTIONS ACC", "CSEMOTIONS F1"]
    before = [float(zero_et["acc"]), float(zero_et["f1"]), float(zero_cs["acc"]), float(zero_cs["f1"])]
    after = [
        float(fine_et["acc"]),
        float(fine_et["macro_f1"]),
        float(fine_cs["acc"]),
        float(fine_cs["macro_f1"]),
    ]

    x = np.arange(len(groups))
    width = 0.34
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    bars_before = ax.bar(
        x - width / 2,
        before,
        width,
        label="免微调",
        color=PALETTE["neutral"],
        edgecolor="black",
        linewidth=0.8,
    )
    bars_after = ax.bar(
        x + width / 2,
        after,
        width,
        label="EmotionTalk 微调后",
        color=PALETTE["blue_secondary"],
        edgecolor="black",
        linewidth=0.8,
        hatch="//",
    )
    annotate_bars(ax, bars_before)
    annotate_bars(ax, bars_after)
    ax.set_xticks(x, groups, rotation=10, ha="right")
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("指标值")
    ax.set_title("语音微调呈现域内提升与跨数据集退化")
    ax.legend(loc="upper right")
    save_figure(fig, out_dir / "v4_audio_finetune_tradeoff")


def build_pose_stability_chart(out_dir: Path) -> None:
    """Plot repeated-seed mean and standard deviation for pose backbones."""
    rows = load_csv(
        PROJECT_ROOT
        / "experiments/pose/ablation/session5_repeated_seed_pilot/session5_repeated_seed_mean_std.csv"
    )
    model_order = ["AGCN", "CTR-GCN"]
    row_by_model = {model: find_row(rows, model_name=model) for model in model_order}
    metric_names = ["Accuracy", "Macro-F1", "UAR"]
    mean_keys = ["eval_acc_mean", "eval_macro_f1_mean", "eval_uar_mean"]
    std_keys = ["eval_acc_std", "eval_macro_f1_std", "eval_uar_std"]
    colors = [PALETTE["blue_main"], PALETTE["red"]]
    hatches = ["", "//"]

    x = np.arange(len(metric_names))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for index, model in enumerate(model_order):
        row = row_by_model[model]
        means = [float(row[key]) for key in mean_keys]
        stds = [float(row[key]) for key in std_keys]
        bars = ax.bar(
            x + (index - 0.5) * width,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=model,
            color=colors[index],
            edgecolor="black",
            linewidth=0.8,
            hatch=hatches[index],
        )
        annotate_bars(ax, bars)

    ax.set_xticks(x, metric_names)
    ax.set_ylim(0, 0.70)
    ax.set_ylabel("5-seed 均值 ± 标准差")
    ax.set_title("IEMOCAP Session5 姿态模型重复实验稳定性")
    ax.legend(loc="upper right")
    save_figure(fig, out_dir / "v4_pose_repeated_seed")


def main() -> int:
    """Generate all V4 charts."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    apply_publication_style()
    build_system_role_diagram(args.out_dir)
    build_evaluation_workflow(args.out_dir)
    build_selection_status_cards(args.out_dir)
    build_text_comparison_chart(args.out_dir)
    build_audio_comparison_chart(args.out_dir)
    build_face_domain_chart(args.out_dir)
    build_pose_evidence_chart(args.out_dir)
    build_integration_roles_diagram(args.out_dir)
    build_primary_metric_chart(args.out_dir)
    build_audio_finetune_chart(args.out_dir)
    build_pose_stability_chart(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
