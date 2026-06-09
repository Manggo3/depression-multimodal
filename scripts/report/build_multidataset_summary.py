"""
阶段 3+4：多数据集统一汇总 + 生成语音情绪识别统一汇报文档。

1. 合并 EmotionTalk + CSEMOTIONS benchmark 结果
2. 生成对比图表 (ACC/F1/RTF)
3. 输出统一 DOCX 汇报文档
"""
import csv
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# --- 数据集配置 ---
DATASETS = OrderedDict({
    "emotiontalk": {
        "name": "EmotionTalk",
        "name_cn": "EmotionTalk",
        "summary_csv": "experiments/audio/emotiontalk_test_benchmark/emotiontalk_audio_benchmark_summary.csv",
        "details_json": "experiments/audio/emotiontalk_test_benchmark/emotiontalk_audio_benchmark_details.json",
        "manifest_csv": "datasets/emotiontalk/manifests/audio_emotiontalk_4class_test.csv",
        "desc": "中文多模态情绪数据集（语音子集），test 1,560 样本",
        "label_dist": "angry=299, happy=108, neutral=1,030, sad=123",
    },
    "csemotions": {
        "name": "CSEMOTIONS",
        "name_cn": "CSEMOTIONS",
        "summary_csv": "experiments/audio/csemotions_benchmark/csemotions_audio_benchmark_summary.csv",
        "details_json": "experiments/audio/csemotions_benchmark/csemotions_audio_benchmark_details.json",
        "manifest_csv": "datasets/csemotions/manifests/audio_csemotions_4class_test.csv",
        "desc": "中文普通话情感语音数据集，test 361 样本",
        "label_dist": "angry=115, happy=90, neutral=74, sad=82",
    },
})

# --- 模型配置 ---
MODEL_ORDER = [
    "emotion2vec_plus_large",
    "emotion2vec_plus_base",
    "sensevoice_small",
    "superb_wav2vec2_er",
]

MODEL_DISPLAY = {
    "emotion2vec_plus_large": {
        "name": "emotion2vec_plus_large",
        "full": "emotion2vec+ Large",
        "family": "emotion2vec+",
        "params": "164M",
    },
    "emotion2vec_plus_base": {
        "name": "emotion2vec_plus_base",
        "full": "emotion2vec+ Base",
        "family": "emotion2vec+",
        "params": "94M",
    },
    "sensevoice_small": {
        "name": "sensevoice_small",
        "full": "SenseVoice Small",
        "family": "SenseVoice",
        "params": "234M",
    },
    "superb_wav2vec2_er": {
        "name": "superb_wav2vec2_er",
        "full": "Wav2Vec2-SUPERB-ER",
        "family": "Wav2Vec2",
        "params": "95M",
    },
}

OUT_DIR = PROJECT_ROOT / "experiments" / "audio" / "multidataset"
REPORT_PATH = PROJECT_ROOT / "docs" / "语音情绪识别模型评测报告.docx"


def load_summary(csv_path: str) -> Dict[str, Dict]:
    """加载 benchmark summary CSV。"""
    rows = {}
    full_path = PROJECT_ROOT / csv_path
    with full_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows[row["model_name"]] = row
    return rows


def count_test_labels(manifest_path: str) -> Dict[str, int]:
    """统计测试集标签分布。"""
    from collections import Counter
    full_path = PROJECT_ROOT / manifest_path
    counter = Counter()
    with full_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            counter[row["label_eval"]] += 1
    return dict(counter)


def build_multidataset_table() -> List[Dict]:
    """构建多数据集统一汇总表。"""
    rows = []
    for ds_key, ds_info in DATASETS.items():
        summary = load_summary(ds_info["summary_csv"])
        label_counts = count_test_labels(ds_info["manifest_csv"])
        total_labels = sum(label_counts.values())

        for model_key in MODEL_ORDER:
            if model_key not in summary:
                continue
            r = summary[model_key]
            display = MODEL_DISPLAY[model_key]

            f1_per_class = {}
            try:
                f1_per_class = eval(r.get("f1_per_class", "{}"))
            except Exception:
                pass

            rows.append({
                "dataset": ds_info["name"],
                "dataset_key": ds_key,
                "model": display["full"],
                "model_key": model_key,
                "family": display["family"],
                "params": display["params"],
                "acc": float(r["accuracy"]),
                "f1": float(r["f1_macro"]),
                "rtf": float(r["rtf_total"]),
                "latency": float(r["avg_infer_seconds_per_sample"]),
                "memory_mb": float(r["param_memory_mb"]),
                "valid_preds": int(r["num_valid_predictions"]),
                "total_samples": int(r["num_samples"]),
                "f1_per_class": f1_per_class,
            })
    return rows


def write_multidataset_csv(rows: List[Dict], path: Path):
    """写入多数据集汇总 CSV。"""
    fieldnames = [
        "dataset", "model", "family", "params",
        "acc", "f1", "rtf", "latency", "memory_mb",
        "valid_preds", "total_samples", "f1_per_class",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            row = dict(r)
            row["f1_per_class"] = str(row.get("f1_per_class", ""))
            writer.writerow(row)
    print(f"[Saved] {path}")


def generate_charts(rows: List[Dict], out_dir: Path):
    """生成对比图表。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    out_dir.mkdir(parents=True, exist_ok=True)

    datasets_list = [d["name"] for d in DATASETS.values()]
    models_list = [MODEL_DISPLAY[m]["full"] for m in MODEL_ORDER]
    colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D"]

    # 构建数据矩阵
    acc_matrix = np.zeros((len(models_list), len(datasets_list)))
    f1_matrix = np.zeros((len(models_list), len(datasets_list)))
    rtf_matrix = np.zeros((len(models_list), len(datasets_list)))

    for r in rows:
        mi = models_list.index(r["model"])
        di = datasets_list.index(r["dataset"])
        acc_matrix[mi, di] = r["acc"]
        f1_matrix[mi, di] = r["f1"]
        rtf_matrix[mi, di] = r["rtf"]

    # --- Chart 1: ACC + F1 grouped bar ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    x = np.arange(len(datasets_list))
    width = 0.18

    for ax_idx, (matrix, title, ax) in enumerate([
        (acc_matrix, "Accuracy (ACC)", axes[0]),
        (f1_matrix, "Macro F1", axes[1]),
    ]):
        for i, (model_name, color) in enumerate(zip(models_list, colors)):
            offset = (i - 1.5) * width
            bars = ax.bar(x + offset, matrix[i], width, label=model_name, color=color,
                          edgecolor="white", linewidth=0.5)
            for bar, val in zip(bars, matrix[i]):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                            f"{val:.3f}", ha="center", va="bottom", fontsize=7, rotation=0)

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(datasets_list, fontsize=11)
        ax.set_ylim(0, max(np.max(matrix) * 1.18, 0.85))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        if ax_idx == 0:
            ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("语音情绪识别模型 — 多数据集 ACC / F1 对比", fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    chart1_path = out_dir / "multidataset_acc_f1_comparison.png"
    fig.savefig(chart1_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {chart1_path}")

    # --- Chart 2: RTF + Latency ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    latency_matrix = np.zeros((len(models_list), len(datasets_list)))
    memory_list = np.zeros(len(models_list))
    for r in rows:
        mi = models_list.index(r["model"])
        di = datasets_list.index(r["dataset"])
        latency_matrix[mi, di] = r["latency"]
        if di == 0:  # 只取一个数据集的显存（两个数据集相同）
            memory_list[mi] = r["memory_mb"]

    # RTF
    ax = axes[0]
    for i, (model_name, color) in enumerate(zip(models_list, colors)):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, rtf_matrix[i], width, label=model_name, color=color,
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, rtf_matrix[i]):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                        f"{val:.4f}", ha="center", va="bottom", fontsize=7)
    ax.set_title("Real-Time Factor (RTF, ↓ 越小越好)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets_list, fontsize=11)
    ax.axhline(y=1.0, color="red", linestyle="--", linewidth=1, alpha=0.5, label="RTF=1 (实时)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=7, loc="upper left")

    # Latency
    ax = axes[1]
    for i, (model_name, color) in enumerate(zip(models_list, colors)):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, latency_matrix[i], width, label=model_name, color=color,
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, latency_matrix[i]):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                        f"{val:.4f}", ha="center", va="bottom", fontsize=7)
    ax.set_title("单条平均推理时延 (s/条, ↓ 越小越好)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets_list, fontsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=7, loc="upper left")

    fig.suptitle("语音情绪识别模型 — 多数据集推理效率对比", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    chart2_path = out_dir / "multidataset_rtf_latency_comparison.png"
    fig.savefig(chart2_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {chart2_path}")

    # --- Chart 3: F1 per class heatmap-style grouped bar ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    emotion_labels = ["happy", "neutral", "sad", "angry"]

    for di, (ds_key, ds_info) in enumerate(DATASETS.items()):
        ax = axes[di]
        ds_rows = [r for r in rows if r["dataset_key"] == ds_key]
        x_cls = np.arange(len(emotion_labels))

        for i, r in enumerate(ds_rows):
            f1_vals = [r["f1_per_class"].get(lbl, 0) for lbl in emotion_labels]
            offset = (i - 1.5) * width
            ax.bar(x_cls + offset, f1_vals, width, label=r["model"],
                   color=colors[i], edgecolor="white", linewidth=0.5)

        ax.set_title(f"{ds_info['name']} — 各类别 F1", fontsize=12, fontweight="bold")
        ax.set_xticks(x_cls)
        ax.set_xticklabels(emotion_labels, fontsize=11)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        if di == 0:
            ax.legend(fontsize=7, loc="lower left")

    fig.suptitle("语音情绪识别模型 — 各类别 F1 对比", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    chart3_path = out_dir / "multidataset_f1_per_class.png"
    fig.savefig(chart3_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {chart3_path}")

    # --- Chart 4: Memory comparison ---
    fig, ax = plt.subplots(figsize=(8, 5))
    x_mem = np.arange(len(models_list))
    bars = ax.bar(x_mem, memory_list, color=colors, edgecolor="white", linewidth=1)
    for bar, val, model_name in zip(bars, memory_list, models_list):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                f"{val:.0f} MB", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title("模型显存占用 (MB)", fontsize=13, fontweight="bold")
    ax.set_xticks(x_mem)
    ax.set_xticklabels(models_list, fontsize=10)
    ax.set_ylabel("Memory (MB)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()
    chart4_path = out_dir / "multidataset_memory_comparison.png"
    fig.savefig(chart4_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {chart4_path}")

    return [chart1_path, chart2_path, chart3_path, chart4_path]


def generate_docx_report(rows: List[Dict], chart_paths: List[Path], out_path: Path):
    """生成统一 DOCX 汇报文档。"""
    from docx import Document
    from docx.shared import Inches, Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn

    doc = Document()

    # --- 页面设置 ---
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

    # --- 样式设置 ---
    style = doc.styles["Normal"]
    style.font.name = "宋体"
    style.font.size = Pt(11)
    style.paragraph_format.line_spacing = 1.5
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    # --- 标题 ---
    title = doc.add_heading("语音情绪识别模型评测报告", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in title.runs:
        run.font.size = Pt(22)

    # 副标题
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("—— 基于 EmotionTalk 与 CSEMOTIONS 的多数据集免微调对比评测")
    run.font.size = Pt(13)
    run.font.color.rgb = RGBColor(100, 100, 100)

    doc.add_paragraph()

    # --- 1. 工程目标与评测定位 ---
    doc.add_heading("1. 工程目标与评测定位", level=1)

    doc.add_paragraph(
        "本报告的目标是在两个中文语音情绪数据集（EmotionTalk、CSEMOTIONS）上，"
        "对 4 个候选语音情绪识别模型进行免微调评测，为后续聊天/对话/问诊等真实中文交互场景"
        "选择一个更适合工程化落地的语音情绪识别模型。"
    )
    doc.add_paragraph("语音模态的测试设计遵循以下原则：")
    for item in [
        "优先中文数据集，尽量贴近项目未来的中文应用场景；",
        "优先免微调评测，先看现成模型直接可用性；",
        "采用多数据集验证，避免只在单一数据集上得出偶然结论；",
        "同时评估效果与工程指标，不仅比较准确率，也比较推理速度、实时性和显存占用。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    # --- 2. 语音模型来源 ---
    doc.add_heading("2. 语音模型来源", level=1)
    doc.add_paragraph("本轮评测固定测试以下 4 个语音情绪识别模型：")

    model_info = [
        ("emotion2vec+ Base", "iic/emotion2vec_plus_base", "FunASR", "94M",
         "情绪识别专用模型（Base），基于 emotion2vec 预训练框架，输出 9 类情绪标签"),
        ("emotion2vec+ Large", "iic/emotion2vec_plus_large", "FunASR", "164M",
         "情绪识别专用模型（Large），emotion2vec 系列中参数规模更大的版本"),
        ("SenseVoice Small", "iic/SenseVoiceSmall", "FunASR", "234M",
         "语音识别+情绪识别联合模型，支持多语言 ASR 和情绪标签输出"),
        ("Wav2Vec2-SUPERB-ER", "superb/wav2vec2-base-superb-er", "Transformers", "95M",
         "在英文 SUPERB 情绪识别任务上微调的 Wav2Vec2 模型，输出 4 类情绪"),
    ]

    table = doc.add_table(rows=len(model_info) + 1, cols=5, style="Light Grid Accent 1")
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["模型名称", "模型 ID", "推理后端", "参数量", "说明"]
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.size = Pt(9)
                run.font.bold = True

    for i, (name, mid, backend, params, desc) in enumerate(model_info):
        row = table.rows[i + 1]
        for j, val in enumerate([name, mid, backend, params, desc]):
            cell = row.cells[j]
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8.5)

    doc.add_paragraph()

    # --- 3. 测试数据集来源 ---
    doc.add_heading("3. 测试数据集来源", level=1)

    ds_descriptions = [
        ("EmotionTalk (主 Benchmark)", [
            "来源：HuggingFace BAAI/EmotionTalk + GitHub flageval-baai/EmotionTalk",
            "语言：中文",
            "Test 样本数：1,560（4类评估标签）",
            "标签分布：angry=299, happy=108, neutral=1,030, sad=123",
            "特点：文本、语音、视频来自同一套语料，neutral 占比显著偏高",
        ]),
        ("CSEMOTIONS (第二 Benchmark)", [
            "来源：HuggingFace AIDC-AI/CSEMOTIONS",
            "语言：中文普通话",
            "Test 样本数：361（4类评估标签）",
            "标签分布：angry=115, happy=90, neutral=74, sad=82",
            "特点：48kHz 高质量录音，标签分布较均衡，原始含 7 类情绪",
        ]),
    ]

    for ds_title, items in ds_descriptions:
        doc.add_heading(ds_title, level=2)
        for item in items:
            doc.add_paragraph(item, style="List Bullet")

    # --- 4. 标签统一方案 ---
    doc.add_heading("4. 标签统一方案", level=1)
    doc.add_paragraph(
        "语音模态不同模型的输出标签和不同数据集的原始标签均不一致，"
        "因此首先进行了统一标签空间设计。"
    )
    doc.add_paragraph("主表统一为 4 类：happy / neutral / sad / angry")
    doc.add_paragraph("统一策略：")
    for item in [
        "保留 happy / neutral / sad / angry 四类核心情绪；",
        "EmotionTalk 原始标签中的 disgusted / fearful / surprised 不在主表中评估（可在附表中保留）；",
        "CSEMOTIONS 原始标签中的 fearful / surprise / playfulness 不在主表中评估；",
        "模型输出标签通过 MODEL_LABEL_MAPS 映射到 4 类评测空间，无法映射的预测不计入主表指标。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    # --- 5. EmotionTalk 主结果 ---
    doc.add_heading("5. EmotionTalk 主结果", level=1)
    doc.add_paragraph(
        "下表为 EmotionTalk test（1,560 样本）上的 4 模型免微调评测结果。"
    )

    et_rows = [r for r in rows if r["dataset_key"] == "emotiontalk"]
    _add_result_table(doc, et_rows, include_per_class=True)

    doc.add_paragraph(
        "EmotionTalk 上 sensevoice_small 的 ACC 最高（0.7239），但 emotion2vec_plus_large "
        "在 F1（0.5589）和有效预测覆盖率（92.6%）上更均衡。wav2vec2-superb-er 在中文数据上表现明显偏弱。"
    )

    # --- 6. 多数据集补充验证 ---
    doc.add_heading("6. 多数据集补充验证", level=1)

    doc.add_heading("6.1 CSEMOTIONS 结果", level=2)
    doc.add_paragraph(
        "下表为 CSEMOTIONS test（361 样本）上的 4 模型免微调评测结果。"
    )

    cs_rows = [r for r in rows if r["dataset_key"] == "csemotions"]
    _add_result_table(doc, cs_rows, include_per_class=True)

    doc.add_paragraph(
        "CSEMOTIONS 上 emotion2vec_plus_large 的 ACC（0.6704）和 F1（0.6698）均为最优。"
        "sensevoice_small 在 CSEMOTIONS 上退化明显（ACC 从 0.72 降至 0.51），"
        "可能与 CSEMOTIONS 为 48kHz 高质量录音、SenseVoice 主要针对 16kHz 语音优化有关。"
    )

    doc.add_heading("6.2 跨数据集对比", level=2)
    doc.add_paragraph("下表汇总两个数据集上的核心指标对比：")

    # Cross-dataset comparison table
    cross_table = doc.add_table(rows=len(MODEL_ORDER) + 1, cols=5, style="Light Grid Accent 1")
    cross_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["模型", "EmotionTalk ACC", "CSEMOTIONS ACC", "EmotionTalk F1", "CSEMOTIONS F1"]):
        cell = cross_table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.size = Pt(9)
                run.font.bold = True

    for i, model_key in enumerate(MODEL_ORDER):
        et = next((r for r in et_rows if r["model_key"] == model_key), None)
        cs = next((r for r in cs_rows if r["model_key"] == model_key), None)
        row = cross_table.rows[i + 1]
        vals = [
            MODEL_DISPLAY[model_key]["full"],
            f"{et['acc']:.4f}" if et else "N/A",
            f"{cs['acc']:.4f}" if cs else "N/A",
            f"{et['f1']:.4f}" if et else "N/A",
            f"{cs['f1']:.4f}" if cs else "N/A",
        ]
        for j, val in enumerate(vals):
            cell = row.cells[j]
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9)

    doc.add_paragraph()

    # --- 7. 关键观察 ---
    doc.add_heading("7. 关键观察", level=1)

    observations = [
        ("跨数据集稳定性：emotion2vec+ 系列最优",
         "emotion2vec_plus_large 和 emotion2vec_plus_base 在两个中文数据集上均表现出稳定的性能。"
         "emotion2vec_plus_large 在两个数据集上的 F1 均为最优（0.5589 / 0.6698），"
         "emotion2vec_plus_base 在两个数据集上的 ACC 均在 0.62~0.67 之间，是最稳定的轻量选择。"),
        ("sensevoice_small 跨数据集退化明显",
         "sensevoice_small 在 EmotionTalk 上 ACC 最高（0.7239），但在 CSEMOTIONS 上骤降至 0.5070。"
         "该模型对数据质量/采样率的敏感度较高，不适合作为需要跨场景稳定输出的主模型。"),
        ("wav2vec2-superb-er 在中文场景整体偏弱",
         "在英文情绪数据上训练的 wav2vec2-superb-er，虽然在 CSEMOTIONS 上比 EmotionTalk 有所提升"
         "（ACC 0.2994→0.4848），但仍然明显落后于 emotion2vec 系列。适合作为对照基线，"
         "不适合中文主推荐。"),
        ("推理效率均满足实时要求",
         "所有 4 个模型的 RTF 均远小于 1（0.0092~0.0502），均满足实时推理需求。"
         "其中 emotion2vec+ 系列 RTF 最优（0.009~0.012），单条推理时延仅 0.04~0.10 秒。"),
        ("模型显存均在可接受范围",
         "所有模型显存占用在 358~893 MB 之间。emotion2vec_plus_base 最轻量（358 MB），"
         "sensevoice_small 最大（893 MB）。即使在边缘设备部署，emotion2vec_plus_base 也是可行的选择。"),
    ]

    for title, desc in observations:
        doc.add_heading(title, level=2)
        doc.add_paragraph(desc)

    # --- 插入图表 ---
    doc.add_heading("7.6 对比图表", level=2)
    for chart_path in chart_paths:
        if chart_path.exists():
            doc.add_picture(str(chart_path), width=Inches(5.5))
            last_paragraph = doc.paragraphs[-1]
            last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            doc.add_paragraph()

    # --- 8. 最终选型建议 ---
    doc.add_heading("8. 最终选型建议", level=1)

    doc.add_heading("8.1 主推荐模型：emotion2vec_plus_large", level=2)
    doc.add_paragraph(
        "推荐理由："
    )
    for item in [
        "在两个中文数据集上 F1 均为最优（0.5589 / 0.6698），跨数据集稳定性最好；",
        "有效预测覆盖率最高（EmotionTalk 92.6%，CSEMOTIONS 100%），输出可靠；",
        "RTF 仅 0.009~0.011，推理速度极快，完全满足实时需求；",
        "模型显存 626 MB，在 GPU 和较好的 CPU 上均可部署；",
        "基于 emotion2vec 框架，后续可考虑在项目中文语音数据上微调以进一步提升效果。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("8.2 轻量备选模型：emotion2vec_plus_base", level=2)
    doc.add_paragraph(
        "推荐理由："
    )
    for item in [
        "参数量仅 94M，模型显存仅 358 MB，最适合资源受限部署场景；",
        "跨数据集表现稳定（ACC 0.67 / 0.63，F1 0.56 / 0.63）；",
        "RTF 最低（0.010~0.012），单条推理时延仅 0.05~0.09 秒；",
        "与 emotion2vec_plus_large 同系列，后续升级路径清晰。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("8.3 不推荐的模型", level=2)
    doc.add_paragraph("sensevoice_small：虽然 EmotionTalk ACC 最高，但跨数据集退化严重，不适合需要稳定输出的场景。")
    doc.add_paragraph("wav2vec2-superb-er：英文训练模型在中文场景整体偏弱，不适合中文主推荐，可保留作为对照基线。")

    # --- 最终选型汇总表 ---
    doc.add_heading("8.4 最终选型汇总", level=2)

    final_table = doc.add_table(rows=3, cols=6, style="Light Grid Accent 1")
    final_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["角色", "模型", "ACC(ET)", "F1(ET)", "ACC(CS)", "F1(CS)"]):
        cell = final_table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.size = Pt(9)
                run.font.bold = True

    # 主推荐
    for j, val in enumerate([
        "主推荐", "emotion2vec+ Large", "0.6346", "0.5589", "0.6704", "0.6698"
    ]):
        cell = final_table.rows[1].cells[j]
        cell.text = val
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.size = Pt(9)
                if j == 0:
                    run.font.bold = True

    # 轻量备选
    for j, val in enumerate([
        "轻量备选", "emotion2vec+ Base", "0.6655", "0.5564", "0.6260", "0.6260"
    ]):
        cell = final_table.rows[2].cells[j]
        cell.text = val
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.size = Pt(9)
                if j == 0:
                    run.font.bold = True

    doc.add_paragraph()
    doc.add_paragraph(
        "结论：语音模态主推荐模型为 emotion2vec_plus_large，轻量备选为 emotion2vec_plus_base。"
        "两个模型同属 emotion2vec+ 系列，可根据部署资源灵活切换，且后续微调链路统一。"
    )

    # --- 保存 ---
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"[Saved] Report: {out_path}")


def _add_result_table(doc, rows: List[Dict], include_per_class: bool = True):
    """在 DOCX 中添加结果表格。"""
    from docx.shared import Pt
    from docx.enum.table import WD_TABLE_ALIGNMENT

    if include_per_class:
        headers = ["模型", "ACC", "F1", "时延(s/条)", "RTF", "显存(MB)",
                   "有效预测", "F1_happy", "F1_neutral", "F1_sad", "F1_angry"]
        ncols = len(headers)
    else:
        headers = ["模型", "ACC", "F1", "时延(s/条)", "RTF", "显存(MB)", "有效预测"]
        ncols = len(headers)

    table = doc.add_table(rows=len(rows) + 1, cols=ncols, style="Light Grid Accent 1")
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.size = Pt(7.5)
                run.font.bold = True

    for i, r in enumerate(rows):
        f1pc = r.get("f1_per_class", {})
        if include_per_class:
            vals = [
                r["model"],
                f"{r['acc']:.4f}", f"{r['f1']:.4f}",
                f"{r['latency']:.4f}", f"{r['rtf']:.4f}", f"{r['memory_mb']:.0f}",
                f"{r['valid_preds']}/{r['total_samples']}",
                f"{f1pc.get('happy', 0):.4f}", f"{f1pc.get('neutral', 0):.4f}",
                f"{f1pc.get('sad', 0):.4f}", f"{f1pc.get('angry', 0):.4f}",
            ]
        else:
            vals = [
                r["model"],
                f"{r['acc']:.4f}", f"{r['f1']:.4f}",
                f"{r['latency']:.4f}", f"{r['rtf']:.4f}", f"{r['memory_mb']:.0f}",
                f"{r['valid_preds']}/{r['total_samples']}",
            ]

        row_cells = table.rows[i + 1]
        for j, val in enumerate(vals):
            cell = row_cells.cells[j]
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(7.5)

    doc.add_paragraph()


def main():
    print("=" * 60)
    print("Phase 3+4: Multi-Dataset Summary & Report Generation")
    print("=" * 60)

    # --- Phase 3: Merge results ---
    print("\n[Phase 3] Building multi-dataset summary...")
    rows = build_multidataset_table()

    # Save unified CSV
    csv_path = OUT_DIR / "multidataset_audio_benchmark_summary.csv"
    write_multidataset_csv(rows, csv_path)

    # Print summary table
    print("\n=== Multi-Dataset Benchmark Summary ===")
    print(f"{'Model':<28} {'Dataset':<14} {'ACC':>8} {'F1':>8} {'RTF':>8} {'Mem(MB)':>10}")
    print("-" * 80)
    for r in rows:
        print(f"{r['model']:<28} {r['dataset']:<14} {r['acc']:>8.4f} {r['f1']:>8.4f} {r['rtf']:>8.4f} {r['memory_mb']:>10.0f}")

    # --- Phase 3: Generate charts ---
    print("\n[Phase 3] Generating comparison charts...")
    chart_paths = generate_charts(rows, OUT_DIR)

    # --- Phase 4: Generate DOCX report ---
    print("\n[Phase 4] Generating unified DOCX report...")
    generate_docx_report(rows, chart_paths, REPORT_PATH)

    # --- Save ranking table ---
    ranking_path = OUT_DIR / "multidataset_model_ranking.csv"
    _write_ranking(rows, ranking_path)

    print("\n" + "=" * 60)
    print("Phase 3+4 Complete!")
    print(f"  Summary CSV: {csv_path}")
    print(f"  Charts: {OUT_DIR}")
    print(f"  Report: {REPORT_PATH}")
    print(f"  Ranking: {ranking_path}")
    print("=" * 60)


def _write_ranking(rows: List[Dict], path: Path):
    """写入统一排序表（按跨数据集平均 F1 排序）。"""
    from collections import defaultdict

    # 计算每个模型在两个数据集上的平均指标
    model_stats = defaultdict(lambda: {"acc_sum": 0, "f1_sum": 0, "rtf_sum": 0, "count": 0})
    for r in rows:
        key = r["model_key"]
        model_stats[key]["acc_sum"] += r["acc"]
        model_stats[key]["f1_sum"] += r["f1"]
        model_stats[key]["rtf_sum"] += r["rtf"]
        model_stats[key]["count"] += 1
        model_stats[key]["family"] = r["family"]
        model_stats[key]["display"] = r["model"]
        model_stats[key]["memory_mb"] = r["memory_mb"]

    ranking = []
    for key, stats in model_stats.items():
        n = stats["count"]
        ranking.append({
            "model": stats["display"],
            "family": stats["family"],
            "avg_acc": round(stats["acc_sum"] / n, 4),
            "avg_f1": round(stats["f1_sum"] / n, 4),
            "avg_rtf": round(stats["rtf_sum"] / n, 4),
            "memory_mb": round(stats["memory_mb"], 0),
            "num_datasets": n,
        })

    ranking.sort(key=lambda x: x["avg_f1"], reverse=True)

    fieldnames = ["rank", "model", "family", "avg_acc", "avg_f1", "avg_rtf", "memory_mb", "num_datasets"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, r in enumerate(ranking):
            r["rank"] = i + 1
            writer.writerow(r)

    print(f"[Saved] {path}")
    print("\n=== Cross-Dataset Ranking (Avg F1) ===")
    for i, r in enumerate(ranking):
        print(f"  {i+1}. {r['model']:<28} Avg ACC={r['avg_acc']:.4f}  Avg F1={r['avg_f1']:.4f}  Avg RTF={r['avg_rtf']:.4f}")


if __name__ == "__main__":
    main()
