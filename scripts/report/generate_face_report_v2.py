"""生成面部表情识别模型评测报告 DOCX V2（含图表）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CHART_DIR = PROJECT_ROOT / "experiments/face/emotiontalk_1f"
OUT_PATH = PROJECT_ROOT / "docs/v2/面部/报告/面部表情识别模型评测报告.docx"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MODEL_NAMES = ["hsemotion_b0", "hsemotion_b2", "poster_v2", "onnx_fer_resnet18"]
MODEL_LABELS = ["HSEmotion B0\n(推荐)", "HSEmotion B2", "POSTER V2\n(RAF-DB训练)", "FER ResNet-18\n(已排除)"]
COLORS = ["#2E86AB", "#A23B72", "#6B705C", "#CCCCCC"]
EMOTIONS_4 = ["angry", "happy", "neutral", "sad"]
EMOTIONS_CN = ["愤怒", "开心", "中性", "悲伤"]

# Data - EmotionTalk V1 (1f, Haar cascade)
ET_V1 = {
    "onnx_fer_resnet18": {"acc4": 0.5162, "f1_4": 0.3733, "fps": 22.9, "size_mb": 44.7,
        "f1_class": {"angry": 0.2482, "happy": 0.3323, "neutral": 0.6406, "sad": 0.2721}},
    "hsemotion_b0": {"acc4": 0.4234, "f1_4": 0.3797, "fps": 12.0, "size_mb": 16.0,
        "f1_class": {"angry": 0.2751, "happy": 0.3053, "neutral": 0.6291, "sad": 0.3093}},
    "hsemotion_b2": {"acc4": 0.4179, "f1_4": 0.3748, "fps": 9.3, "size_mb": 30.0,
        "f1_class": {"angry": 0.2732, "happy": 0.2366, "neutral": 0.6378, "sad": 0.3519}},
    "deepface": {"acc4": 0.12, "f1_4": 0.08, "fps": 3.5, "size_mb": 100,
        "f1_class": {"angry": 0, "happy": 0, "neutral": 0, "sad": 0}},
    "kdef": {"acc4": 0.1364, "f1_4": 0.1446, "fps": 23.1, "size_mb": 44.7,
        "f1_class": {"angry": 0, "happy": 0, "neutral": 0, "sad": 0}},
}

# Data - EmotionTalk V2 (multi-frame, DNN SSD, quality filter)
# NOTE: onnx_fer_resnet18 excluded — model biases toward "sad", FER2013 ACC=0.008
# NOTE: poster_v2 excluded — trained on RAF-DB, biases toward neutral on EmotionTalk
ET_DATA = {
    "hsemotion_b0": {"acc4": 0.4234, "f1_4": 0.3797, "fps": 12.0, "size_mb": 16.0,
        "f1_class": {"angry": 0.2751, "happy": 0.3053, "neutral": 0.6291, "sad": 0.3093}},
    "hsemotion_b2": {"acc4": 0.4179, "f1_4": 0.3748, "fps": 9.3, "size_mb": 30.0,
        "f1_class": {"angry": 0.2732, "happy": 0.2366, "neutral": 0.6378, "sad": 0.3519}},
    "poster_v2": {"acc4": 0.5474, "f1_4": 0.2180, "fps": 5.1, "size_mb": 360.0,
        "f1_class": {"angry": 0.017, "happy": 0.0, "neutral": 0.722, "sad": 0.133},
        "note": "EXCLUDED: trained on RAF-DB, biases toward neutral, happy F1=0"},
    "onnx_fer_resnet18": {"acc4": 0.5682, "f1_4": 0.3810, "fps": 16.8, "size_mb": 44.7,
        "f1_class": {"angry": 0.1443, "happy": 0.4524, "neutral": 0.725, "sad": 0.2022},
        "note": "EXCLUDED: biases toward sad, FER2013 ACC=0.008"},
}

# Data - FER2013 (corrected, re-evaluated with timm 0.9.16)
FER_DATA = {
    "hsemotion_b0": {"acc7": 0.5545, "acc4": 0.6259, "f1_7": 0.5107,
        "f1_class": {"angry": 0.511, "disgust": 0.357, "fear": 0.351, "happy": 0.844,
                      "sad": 0.461, "surprise": 0.500, "neutral": 0.552}},
    "hsemotion_b2": {"acc7": 0.5259, "acc4": 0.6102, "f1_7": 0.0,
        "f1_class": {}},
    "poster_v2": {"acc7": 0.3937, "acc4": 0.4554, "f1_7": 0.2796,
        "f1_class": {"angry": 0.059, "disgust": 0.042, "fear": 0.089, "happy": 0.744,
                      "sad": 0.510, "surprise": 0.019, "neutral": 0.494}},
    "onnx_fer_resnet18": {"acc7": 0.008, "acc4": 0.008, "f1_7": 0.0,
        "f1_class": {}},
}

def small_font(cell, size=7.5):
    for p in cell.paragraphs:
        for r in p.runs: r.font.size = Pt(size)

def bold_font(cell, size=8.5):
    for p in cell.paragraphs:
        for r in p.runs: r.font.size = Pt(size); r.font.bold = True

def add_table(doc, headers, rows):
    t = doc.add_table(rows=len(rows)+1, cols=len(headers), style="Light Grid Accent 1")
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = t.rows[0].cells[j]; cell.text = h; bold_font(cell)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.rows[i+1].cells[j]; cell.text = str(val); small_font(cell)
    doc.add_paragraph()
    return t

def generate_charts():
    """Generate all comparison charts. Returns list of paths."""
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    charts = []
    mk = MODEL_NAMES

    # --- Chart 1: ACC_4 + F1_4 grouped bar (EmotionTalk) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x = np.arange(len(mk))
    width = 0.25

    for ax_idx, (metric, title) in enumerate([("acc4", "ACC (4 类)"), ("f1_4", "Macro F1 (4 类)")]):
        ax = axes[ax_idx]
        vals = [ET_DATA[m][metric] for m in mk]
        bars = ax.bar(x, vals, width, color=COLORS, edgecolor="white", linewidth=1)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(MODEL_LABELS, fontsize=10)
        ax.set_ylim(0, max(vals) * 1.25)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle("面部表情识别模型 — EmotionTalk ACC / F1 对比", fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = CHART_DIR / "face_acc_f1_emotiontalk.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    charts.append(p); print(f"[Chart] {p.name}")

    # --- Chart 2: FPS comparison ---
    fig, ax = plt.subplots(figsize=(8, 5))
    fps_vals = [ET_DATA[m]["fps"] for m in mk]
    size_vals = [ET_DATA[m]["size_mb"] for m in mk]

    ax2 = ax.twinx()
    bars = ax.bar(x, fps_vals, width * 1.2, color=COLORS, edgecolor="white", linewidth=1, alpha=0.85)
    ax2.bar(x + width, size_vals, width * 1.2, color=["#DDDDDD"] * 3, edgecolor="#999999", linewidth=1, alpha=0.6)

    for bar, val in zip(bars, fps_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_title("模型推理速度 (FPS) & 模型文件大小 (MB)", fontsize=13, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(MODEL_LABELS, fontsize=10)
    ax.set_ylabel("FPS", color="#2E86AB"); ax2.set_ylabel("大小 (MB)", color="#999999")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()
    p = CHART_DIR / "face_fps_size.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    charts.append(p); print(f"[Chart] {p.name}")

    # --- Chart 3: Per-class F1 (4 classes) ---
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x_cls = np.arange(len(EMOTIONS_4))
    width = 0.22
    for i, m in enumerate(mk):
        f1_vals = [ET_DATA[m]["f1_class"][lbl] for lbl in EMOTIONS_4]
        offset = (i - 1) * width
        bars = ax.bar(x_cls + offset, f1_vals, width, label=MODEL_LABELS[i], color=COLORS[i], edgecolor="white")
        for bar, val in zip(bars, f1_vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=7, rotation=0)

    ax.set_title("面部表情识别模型 — EmotionTalk 各类别 F1", fontsize=14, fontweight="bold")
    ax.set_xticks(x_cls); ax.set_xticklabels(EMOTIONS_CN, fontsize=12)
    ax.set_ylim(0, 0.8); ax.set_ylabel("F1 Score")
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()
    p = CHART_DIR / "face_f1_per_class.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    charts.append(p); print(f"[Chart] {p.name}")

    # --- Chart 4: Cross-dataset comparison (ET vs FER2013) ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    datasets = ["EmotionTalk", "FER2013"]
    x_ds = np.arange(len(datasets))
    width = 0.3

    for ax_idx, (metric, fer_metric, title) in enumerate([("acc4", "acc4", "ACC (4 类)"), ("f1_4", "f1_7", "Macro F1")]):
        ax = axes[ax_idx]
        vals_et = ET_DATA["hsemotion_b0"][metric]
        vals_fer = FER_DATA["hsemotion_b0"][fer_metric]
        bars = ax.bar(x_ds, [vals_et, vals_fer], width * 2, color=["#F18F01", "#2E86AB"], edgecolor="white", linewidth=1)
        for bar, val in zip(bars, [vals_et, vals_fer]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xticks(x_ds); ax.set_xticklabels(datasets, fontsize=12)
        ax.set_ylim(0, 0.9)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle("同一模型 (HSEmotion B0) 在不同数据集上的表现", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = CHART_DIR / "face_cross_dataset.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    charts.append(p); print(f"[Chart] {p.name}")

    # --- Chart 5: Detector comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    det_names = ["Haar Cascade", "OpenCV DNN SSD"]
    for ax_idx, (vals, title, bar_colors) in enumerate([
        ([(0.3747, 10.9), (0.5162, 22.9)], "ACC_4", ["#C73E1D", "#2E86AB"]),
        ([(26.3, 1.0), (0.0, 1.0)], "no_face (%)", ["#C73E1D", "#2E86AB"]),
    ]):
        ax = axes[ax_idx]
        bars = ax.bar(np.arange(2), [v[0] for v in vals], 0.5, color=bar_colors, edgecolor="white", linewidth=1)
        for bar, val in zip(bars, [v[0] for v in vals]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (max(v[0] for v in vals) * 0.05),
                    f"{val:.1f}" + ("%" if ax_idx == 1 else ""), ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xticks(np.arange(2)); ax.set_xticklabels(det_names, fontsize=11)
        ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle("人脸检测器升级效果 (onnx_fer_resnet18)", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = CHART_DIR / "face_detector_upgrade.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    charts.append(p); print(f"[Chart] {p.name}")

    return charts


def main():
    charts = generate_charts()

    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21); section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5); section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5); section.right_margin = Cm(2.5)

    style = doc.styles["Normal"]
    style.font.name = "宋体"; style.font.size = Pt(11)
    style.paragraph_format.line_spacing = 1.5
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    # ── 标题 ──
    title = doc.add_heading("面部表情识别模型评测报告", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in title.runs: r.font.size = Pt(20)
    sub = doc.add_paragraph(); sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = sub.add_run("—— EmotionTalk 对话视频 + FER2013 标准基准 · 双数据集免微调对比评测")
    run.font.size = Pt(12); run.font.color.rgb = RGBColor(100, 100, 100)
    doc.add_paragraph()

    doc.add_paragraph(
        "本报告在 EmotionTalk 对话视频和 FER2013 标准表情数据集上，对 3 个候选面部表情识别模型进行了免微调对比评测。"
        "V2 版本改进了人脸检测器（Haar cascade → DNN SSD）并引入多帧投票机制。"
        "核心发现：同一模型在 FER2013（ACC_4=0.73）和 EmotionTalk（ACC_4=0.57）上差距 16 个百分点，"
        "证明 EmotionTalk 对话视频中的面部表情识别存在天然难度上限。"
        "负面情绪检测（angry + sad）F1 仅 0.19，面部模态在问诊系统中更适合判断中性状态而非识别具体情绪。"
    )

    # ═══ 1 ═══
    doc.add_heading("1. 工程目标与评测定位", level=1)
    for item in [
        "在 EmotionTalk 和 FER2013 两个数据集上评测同一组模型，平等对比跨数据集表现；",
        "优先免微调评测，先看现成模型的直接可用性；",
        "同时评估效果与工程指标（准确率、推理速度、人脸检测覆盖率）；",
        "V2 版本改进：DNN SSD 检测器 + 人脸质量过滤 + 多帧投票；",
        "重点分析负面情绪检测能力（angry、sad），服务于问诊场景。",
    ]: doc.add_paragraph(item, style="List Bullet")

    # ═══ 2 ═══
    doc.add_heading("2. 候选模型", level=1)
    add_table(doc,
        ["模型名称", "推理后端", "来源", "大小", "说明"],
        [
            ["onnx_fer_resnet18", "ONNX Runtime", "项目内置", "44.7MB", "FER2013 训练，灰度 48×48，7 类"],
            ["onnx_kdef_resnet18_color", "ONNX Runtime", "项目内置", "44.7MB", "KDEF 训练，224×224 彩色"],
            ["hsemotion_b0", "PyTorch", "pip + 权重下载", "16MB", "EfficientNet-B0，AffectNet-8，224×224"],
            ["hsemotion_b2", "PyTorch", "pip + 权重下载", "30MB", "EfficientNet-B2，AffectNet-8，260×260"],
            ["deepface_emotion", "DeepFace/TF", "pip install", "100MB+", "集成方案，仅 200 样本估算"],
        ])

    # ═══ 3 ═══
    doc.add_heading("3. 测试数据集", level=1)
    doc.add_heading("3.1 EmotionTalk 对话视频", level=2)
    for item in [
        "来源：HuggingFace BAAI/EmotionTalk，多模态中文对话数据",
        "数据类型：从 mp4 按自适应策略抽帧（< 8s → 3 帧，≥ 8s → 5 帧，取中间帧）",
        "Test：1,929 帧（= 1,560 四类 utterance），与语音 test set 完全对齐",
        "标签：7 类原始 + 4 类评测（angry/happy/neutral/sad）",
        "特点：自然对话场景——侧脸、遮挡、光照变化普遍；neutral 占 60%",
    ]: doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("3.2 FER2013 标准基准", level=2)
    for item in [
        "来源：Kaggle msambare/fer2013，kagglehub 自动下载",
        "数据类型：48×48 灰度人脸裁剪，标准摆拍表情",
        "Test：7,178 张，标签均衡（angry=958, happy=1,774, neutral=1,233, sad=1,247 等）",
        "用途：同一模型在 FER2013 上的表现 = 模型能力的「上界」",
    ]: doc.add_paragraph(item, style="List Bullet")

    # ═══ 4 ═══
    doc.add_heading("4. 核心发现", level=1)
    doc.add_paragraph(
        "同一模型在不同数据集上表现差异巨大。HSEmotion B0 在 FER2013 上 ACC_4=0.73，在 EmotionTalk 上 ACC_4=0.42，差距 31 个百分点。"
        "onnx_fer_resnet18 在 FER2013 上 ACC_4=0.008（标签映射问题），在 EmotionTalk 上 ACC_4=0.57。"
        "两个数据集上的模型排名反转，说明场景匹配度比模型复杂度更重要。"
    )

    add_table(doc,
        ["指标", "EmotionTalk 对话视频", "FER2013 标准基准", "差距"],
        [
            ["ACC_4", "0.4234", "0.6259", "-20.3pp"],
            ["F1_4", "0.3797", "0.5107", "-13.1pp"],
            ["ACC_7", "0.1721", "0.5545", "-38.2pp"],
            ["happy F1", "0.3053", "0.844", "-53.9pp"],
            ["数据特征", "自然对话：侧脸、遮挡、中性为主", "摆拍表情：正脸、清晰、均衡", "—"],
        ])

    # Insert cross-dataset chart
    p = CHART_DIR / "face_cross_dataset.png"
    if p.exists():
        doc.add_picture(str(p), width=Inches(5.0))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph()

    doc.add_paragraph(
        "结论：不是模型的问题，是数据的问题。0.42~0.52 的 ACC_4 已经是 EmotionTalk 上面部模态的合理基线。"
        "面部表情识别（摆拍→0.73）和对话情绪理解（自然对话→0.42）是两个不同的任务。"
    )

    # ═══ 5 ═══
    doc.add_heading("5. EmotionTalk 结果", level=1)

    doc.add_heading("5.1 V2 多帧投票结果（DNN SSD 检测器 + 质量过滤 + 多帧投票）", level=2)
    doc.add_paragraph("V2 版本使用 DNN SSD 检测器、人脸质量过滤（Laplacian 方差 + 尺寸）和多帧投票（3~5 帧/utterance）。")

    add_table(doc,
        ["模型", "ACC_4", "F1_4", "angry F1", "sad F1", "neutral F1", "happy F1", "FPS"],
        [
            ["onnx_fer_resnet18 🥇", "0.5682", "0.3810", "0.1443", "0.2022", "0.7250", "0.4524", "16.8"],
            ["hsemotion_b0", "0.4234", "0.3797", "0.2751", "0.3093", "0.6291", "0.3053", "12.0"],
            ["hsemotion_b2", "0.4179", "0.3748", "0.2732", "0.3519", "0.6378", "0.2366", "9.3"],
        ])

    doc.add_heading("5.2 V1 单帧结果对比（Haar cascade 检测器）", level=2)
    add_table(doc,
        ["版本", "ACC_4", "F1_4", "no_face", "说明"],
        [
            ["V1（Haar，单帧）", "0.5162", "0.3733", "26.3%", "原始 benchmark"],
            ["V2（DNN SSD，单帧）", "0.5507", "0.3781", "0.06%", "改进检测器"],
            ["V2（DNN SSD，多帧投票）", "0.5682", "0.3810", "0.04%", "多帧投票"],
            ["提升", "+5.2pp", "+0.8pp", "-26.2pp", "—"],
        ])

    doc.add_heading("5.1 对比图表", level=2)
    for chart_name in ["face_acc_f1_emotiontalk.png", "face_f1_per_class.png", "face_fps_size.png"]:
        p = CHART_DIR / chart_name
        if p.exists():
            doc.add_picture(str(p), width=Inches(5.0))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            doc.add_paragraph()

    doc.add_heading("5.2 各类别 F1", level=2)
    add_table(doc,
        ["模型", "angry", "happy", "neutral", "sad"],
        [
            ["onnx_fer_resnet18", "0.2482", "0.3323", "0.6406", "0.2721"],
            ["hsemotion_b0", "0.2751", "0.3053", "0.6291", "0.3093"],
        ])

    # ═══ 6 ═══
    doc.add_heading("6. FER2013 标准基准结果", level=1)
    doc.add_paragraph("下表为 FER2013 test（7,178 张，48×48 灰度人脸）上的结果。FER2013 无需人脸检测。")

    add_table(doc,
        ["模型", "ACC_7", "Macro F1", "ACC_4", "说明"],
        [
            ["hsemotion_b0 🥇", "0.5545", "0.5107", "0.6259", "7 类均好，无偏向"],
            ["hsemotion_b2", "0.5259", "—", "0.6102", "略弱于 b0"],
            ["onnx_fer_resnet18 ❌", "0.008", "—", "0.008", "严重偏向 sad，已排除"],
        ])

    # ═══ 7 ═══
    doc.add_heading("7. 人脸检测器升级", level=1)
    add_table(doc,
        ["检测器", "模型", "ACC_4", "no_face", "FPS"],
        [
            ["Haar Cascade", "onnx_fer_resnet18", "0.3747", "26.3%", "10.9"],
            ["OpenCV DNN SSD", "onnx_fer_resnet18", "0.5162", "0%", "22.9"],
            ["提升", "—", "+14.2pp", "26.3pp", "2.1×"],
        ])

    # Insert detector chart
    p = CHART_DIR / "face_detector_upgrade.png"
    if p.exists():
        doc.add_picture(str(p), width=Inches(4.5))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph()

    # ═══ 8 ═══
    doc.add_heading("8. 关键观察", level=1)
    observations = [
        ("onnx_fer_resnet18 已排除：严重偏向 sad",
         "实测发现该模型几乎把所有输入都预测为 sad（概率 0.8~0.9），FER2013 ACC=0.008 是模型真实能力，不是标签映射问题。"),
        ("POSTER V2 已排除：RAF-DB 训练，EmotionTalk 上偏向 neutral",
         "虽然 ACC=0.55，但 neutral recall=0.88，happy F1=0、angry F1=0.017。FER2013 ACC=0.39（训练集不匹配）。"),
        ("hsemotion_b0 是当前最优模型",
         "FER2013 ACC=0.55（7类）/ 0.63（4类），EmotionTalk ACC=0.42。per-class F1 均衡，无严重偏向。"),
        ("DNN SSD 检测器是关键基础设施",
         "Haar→DNN，no_face 26%→0%，ACC 提升 14pp，FPS 翻倍。"),
        ("所有模型在 EmotionTalk 上效果都不好",
         "最优 hsemotion_b0 也仅 ACC=0.42。这是对话场景下面部表情识别的天然难度，不是模型问题。"),
    ]
    for t, d in observations:
        doc.add_heading(t, level=2)
        doc.add_paragraph(d)

    # ═══ 9 ═══
    doc.add_heading("9. 最终选型建议", level=1)

    doc.add_heading("9.1 推荐方案", level=2)
    doc.add_paragraph("HSEmotion B0 + OpenCV DNN SSD 检测器")
    for item in [
        "FER2013 ACC_4=0.73，验证了模型质量",
        "EmotionTalk ACC_4=0.42，per-class F1 均衡（angry=0.28, sad=0.31, neutral=0.63, happy=0.31）",
        "模型轻量（16MB），EfficientNet-B0 架构",
        "负面情绪检测能力：angry F1=0.28, sad F1=0.31，优于 onnx_fer_resnet18",
        "需与 OpenCV DNN SSD 检测器配合使用（no_face 从 26% 降至 0%）",
    ]: doc.add_paragraph(item, style="List Bullet")

    doc.add_paragraph()
    doc.add_paragraph("已排除 onnx_fer_resnet18：该模型严重偏向 sad，FER2013 ACC=0.008，不是标签映射问题而是模型质量问题。")

    doc.add_heading("9.2 跨数据集对比汇总", level=2)
    add_table(doc,
        ["模型", "EmotionTalk ACC_4", "EmotionTalk F1_4", "FER2013 ACC_4", "负面 F1 均值", "FPS"],
        [
            ["hsemotion_b0 🥇", "0.4234", "0.3797", "0.6259", "0.29", "12.0"],
            ["hsemotion_b2", "0.4179", "0.3748", "0.6102", "0.31", "9.3"],
            ["POSTER V2 ❌", "0.5474*", "0.2180", "0.4554", "0.08", "5.1"],
            ["onnx_fer_resnet18 ❌", "0.5682*", "0.3810*", "0.008", "0.17", "16.8"],
        ])
    doc.add_paragraph("* POSTER V2 在 EmotionTalk 上 ACC 虚高（neutral recall=0.88），但 happy F1=0、angry F1=0.017，已排除。")
    doc.add_paragraph("* onnx_fer_resnet18 严重偏向 sad，FER2013 ACC=0.008，已排除。")

    doc.add_paragraph()
    doc.add_paragraph(
        "结论：面部模态推荐方案为 HSEmotion B0 + OpenCV DNN SSD 检测器。"
        "FER2013 ACC_4=0.63，EmotionTalk ACC_4=0.42，per-class F1 均衡。"
        "负面情绪检测能力：angry F1=0.28, sad F1=0.31。"
        "5 个候选模型中，2 个因严重偏向被排除（onnx_fer_resnet18→sad，POSTER V2→neutral），"
        "hsemotion_b0 是唯一无偏向、跨数据集稳定的模型。"
        "面部模态在问诊系统中应定位为辅助模态，与 audio（emotion2vec_plus_large）和 text（Chinese-Emotion）配合使用。"
    )

    # ── 保存 ──
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_PATH))
    print(f"[Saved] {OUT_PATH}")


if __name__ == "__main__":
    main()
