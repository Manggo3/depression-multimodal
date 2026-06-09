import argparse
import json
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


PRETTY_NAMES = {
    "erlangshen_110m": "Erlangshen-110M",
    "erlangshen_330m": "Erlangshen-330M",
    "uer_jd_binary": "UER JD Binary",
    "uer_dianping": "UER Dianping",
    "uer_jd_full": "UER JD Full",
    "wjl110_emotion_classifier": "WJL110 Emotion",
    "johnson8187_chinese_emotion": "Chinese-Emotion",
}

MODEL_SOURCES = {
    "erlangshen_110m": ["Erlangshen-110M", "IDEA-CCNL（封神榜/Fengshenbang-LM）", "https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"],
    "erlangshen_330m": ["Erlangshen-330M", "IDEA-CCNL（封神榜/Fengshenbang-LM）", "https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-330M-Sentiment"],
    "uer_jd_binary": ["UER JD Binary", "UER", "https://huggingface.co/uer/roberta-base-finetuned-jd-binary-chinese"],
    "uer_dianping": ["UER Dianping", "UER", "https://huggingface.co/uer/roberta-base-finetuned-dianping-chinese"],
    "uer_jd_full": ["UER JD Full", "UER", "https://huggingface.co/uer/roberta-base-finetuned-jd-full-chinese"],
    "wjl110_emotion_classifier": ["WJL110 Emotion", "WJL110", "https://huggingface.co/WJL110/emotion-classifier"],
    "johnson8187_chinese_emotion": ["Chinese-Emotion", "Johnson8187", "https://huggingface.co/Johnson8187/Chinese-Emotion"],
}

DATASET_ROWS = {
    "emotiontalk": [
        "EmotionTalk",
        "主 benchmark；中文多模态对话",
        "https://huggingface.co/datasets/BAAI/Emotiontalk",
        "官方中文多模态情绪数据，与你的四模态主线一致。",
    ],
    "johnson": [
        "Chinese_Multi-Emotion_Dialogue_Dataset",
        "补充 benchmark；中文对话文本",
        "https://huggingface.co/datasets/Johnson8187/Chinese_Multi-Emotion_Dialogue_Dataset",
        "用于验证结论不是只在 EmotionTalk 上成立。",
    ],
    "tix": [
        "TIX007/chinese-sentiment",
        "补充压力测试；中文短文本情感",
        "https://huggingface.co/datasets/TIX007/chinese-sentiment",
        "更偏通用情感，不如前两者贴近对话场景。",
    ],
}

EMOTIONTALK_MAPPING = [
    ["happy", "positive", "积极情绪，映射为正向"],
    ["neutral", "neutral", "中性情绪，直接保留"],
    ["sad", "negative", "消极情绪，映射为负向"],
    ["angry", "negative", "消极情绪，映射为负向"],
    ["disgust", "negative", "消极情绪，映射为负向"],
    ["fear", "negative", "消极情绪，映射为负向"],
    ["surprised", "drop", "语义方向不稳定，首轮主表剔除"],
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build unified text report.")
    parser.add_argument("--emotiontalk-csv", type=str, default="experiments/text/emotiontalk_3class_benchmark_val_test_summary.csv")
    parser.add_argument("--emotiontalk-summary-json", type=str, default="datasets/emotiontalk/manifests/text_emotiontalk_3class_summary.json")
    parser.add_argument("--johnson-csv", type=str, default="experiments/text/johnson_dialogue_benchmark/text_benchmark_summary.csv")
    parser.add_argument("--tix-csv", type=str, default="experiments/text/tix_chinese_sentiment_benchmark_test/text_benchmark_summary.csv")
    parser.add_argument("--out-dir", type=str, default="docs/v2/文本/text_selection_unified")
    return parser.parse_args()


def fmt(v: float, digits: int = 4) -> str:
    return f"{float(v):.{digits}f}"


def add_table(document: Document, headers: List[str], rows: List[List[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr[i].text = text
    for row in rows:
        cells = table.add_row().cells
        for i, text in enumerate(row):
            cells[i].text = text


def build_mapping_chart(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    left_x, right_x = 0.8, 6.7
    left_y = [8.4, 7.15, 5.9, 4.65, 3.4, 2.15, 0.9]
    labels = ["happy", "neutral", "sad", "angry", "disgust", "fear", "surprised"]
    right_targets = {
        "positive": (right_x, 7.8, "#d7efe0"),
        "neutral": (right_x, 5.0, "#e7ebef"),
        "negative": (right_x, 2.2, "#f6ddd5"),
    }
    arrow_targets = {
        "happy": "positive",
        "neutral": "neutral",
        "sad": "negative",
        "angry": "negative",
        "disgust": "negative",
        "fear": "negative",
        "surprised": None,
    }
    for name, (x, y, color) in right_targets.items():
        patch = FancyBboxPatch((x, y), 2.2, 1.0, boxstyle="round,pad=0.18", facecolor=color, edgecolor="black")
        ax.add_patch(patch)
        ax.text(x + 1.1, y + 0.5, name, ha="center", va="center", fontsize=12, weight="bold")
    for y, label in zip(left_y, labels):
        patch = FancyBboxPatch((left_x, y), 2.2, 0.86, boxstyle="round,pad=0.15", facecolor="#f5f5f5", edgecolor="black")
        ax.add_patch(patch)
        ax.text(left_x + 1.1, y + 0.43, label, ha="center", va="center", fontsize=11)
        target = arrow_targets[label]
        if target is None:
            ax.annotate("", xy=(5.4, y + 0.43), xytext=(3.0, y + 0.43), arrowprops=dict(arrowstyle="->", lw=1.4, linestyle="--"))
            ax.text(5.55, y + 0.43, "drop", ha="left", va="center", fontsize=11, color="#b3541e", weight="bold")
        else:
            tx, ty, _ = right_targets[target]
            ax.annotate("", xy=(tx, ty + 0.5), xytext=(3.0, y + 0.43), arrowprops=dict(arrowstyle="->", lw=1.6))
    ax.text(0.8, 9.55, "EmotionTalk raw 7 labels", fontsize=13, weight="bold")
    ax.text(6.7, 9.55, "Benchmark 3 polarity labels", fontsize=13, weight="bold")
    ax.set_title("EmotionTalk Text Label Mapping Used in This Benchmark", fontsize=13, pad=10)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def build_emotiontalk_chart(df: pd.DataFrame, out_path: Path) -> None:
    data = df.sort_values("accuracy", ascending=False).copy()
    labels = [PRETTY_NAMES.get(x, x) for x in data["model_name"]]
    x = range(len(data))
    plt.figure(figsize=(11, 5.8))
    width = 0.38
    plt.bar([i - width / 2 for i in x], data["accuracy"], width=width, label="Accuracy", color="#2f6c8f")
    plt.bar([i + width / 2 for i in x], data["macro_f1"], width=width, label="F1", color="#d9853b")
    plt.xticks(list(x), labels, rotation=20, ha="right")
    plt.ylim(0, max(0.65, float(data[["accuracy", "macro_f1"]].max().max()) + 0.05))
    plt.ylabel("Score")
    plt.title("EmotionTalk Test Split")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def build_multidataset_chart(df: pd.DataFrame, out_path: Path) -> None:
    pivot = df.pivot_table(index="pretty_name", columns="dataset", values="accuracy")
    plt.figure(figsize=(8.8, 5.6))
    for dataset in ["EmotionTalk", "Chinese_Multi-Emotion_Dialogue_Dataset", "TIX007/chinese-sentiment"]:
        plt.plot(pivot.index, pivot[dataset], marker="o", label=dataset)
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Across Three Chinese Text Datasets")
    plt.legend()
    plt.grid(alpha=0.25, linestyle="--")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    emotiontalk_meta = json.loads(Path(args.emotiontalk_summary_json).read_text(encoding="utf-8"))
    emotiontalk = pd.read_csv(args.emotiontalk_csv)
    emotiontalk = emotiontalk[emotiontalk["split"] == "test"].copy()
    johnson = pd.read_csv(args.johnson_csv).copy()
    tix = pd.read_csv(args.tix_csv).copy()

    for df in [emotiontalk, johnson, tix]:
        df["pretty_name"] = df["model_name"].map(PRETTY_NAMES)

    emotiontalk["dataset"] = "EmotionTalk"
    johnson["dataset"] = "Chinese_Multi-Emotion_Dialogue_Dataset"
    tix["dataset"] = "TIX007/chinese-sentiment"
    combined = pd.concat([emotiontalk, johnson, tix], ignore_index=True)
    combined.to_csv(out_dir / "unified_text_benchmark_summary.csv", index=False, encoding="utf-8-sig")

    mapping_chart = out_dir / "text_label_mapping.png"
    emotiontalk_chart = out_dir / "emotiontalk_scores.png"
    multidataset_chart = out_dir / "multidataset_trends.png"
    build_mapping_chart(mapping_chart)
    build_emotiontalk_chart(emotiontalk, emotiontalk_chart)
    build_multidataset_chart(combined, multidataset_chart)

    emotiontalk_best = emotiontalk.sort_values(["accuracy", "macro_f1"], ascending=False).iloc[0]
    johnson_best = johnson.sort_values(["accuracy", "macro_f1"], ascending=False).iloc[0]
    tix_best = tix.sort_values(["accuracy", "macro_f1"], ascending=False).iloc[0]

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("中文文本模型比较与最终选型统一汇报")
    run.bold = True
    run.font.size = Pt(16)

    doc.add_paragraph(
        "本汇报将 EmotionTalk 主测试、两个补充中文数据集验证，以及最终工程选型结论整合到同一份文档中，避免主报告与补充材料割裂。"
    )

    doc.add_heading("1. 工程目标与评测定位", level=1)
    doc.add_paragraph(
        "最终目标是为聊天、对话、问诊等中文交互场景选择可工程落地的文本情绪识别模型，而不是为单个 benchmark 做最优比赛成绩。"
    )
    doc.add_paragraph(
        "因此，本次选型同时看三类信息：一是识别效果，二是单条推理时延与显存，三是模型在不同中文数据集上的稳定性。"
    )

    doc.add_heading("2. 候选模型与来源", level=1)
    add_table(
        doc,
        ["模型", "来源团队/发布者", "来源网址"],
        [MODEL_SOURCES[k] for k in PRETTY_NAMES.keys()],
    )

    doc.add_heading("3. 测试数据集设计", level=1)
    add_table(
        doc,
        ["数据集", "定位", "来源网址", "说明"],
        [DATASET_ROWS["emotiontalk"], DATASET_ROWS["johnson"], DATASET_ROWS["tix"]],
    )
    doc.add_paragraph(
        "其中 EmotionTalk 是主 benchmark，因为它是中文多模态对话数据，与你的四模态主线一致；另两个数据集用于降低“单数据集偶然结论”的风险。"
    )

    doc.add_heading("4. EmotionTalk 主测试方案", level=1)
    doc.add_paragraph(
        f"EmotionTalk 文本部分当前共整理出 {emotiontalk_meta['num_eval_rows']} 条可评测样本。由于候选模型原生标签空间不一致，主表统一采用三分类情感极性任务：positive / neutral / negative。"
    )
    doc.add_picture(str(mapping_chart), width=Inches(6.3))
    add_table(doc, ["EmotionTalk原始标签", "主表标签", "说明"], EMOTIONTALK_MAPPING)
    doc.add_paragraph(
        "本轮统一采用免微调设置，不额外在 EmotionTalk 上重训练文本模型，只比较同一批样本上的直接推理效果。"
    )

    doc.add_heading("5. EmotionTalk 主结果", level=1)
    emotiontalk_rows = []
    for _, row in emotiontalk.sort_values(["accuracy", "macro_f1"], ascending=False).iterrows():
        emotiontalk_rows.append([
            row["pretty_name"],
            fmt(row["accuracy"]),
            fmt(row["macro_f1"]),
            fmt(row["avg_infer_seconds_per_text"]),
            fmt(row["param_memory_mb"], 1),
        ])
    add_table(doc, ["模型", "Test ACC", "F1", "单条平均推理时延(s/条)", "显存(MB)"], emotiontalk_rows)
    doc.add_picture(str(emotiontalk_chart), width=Inches(6.4))

    doc.add_heading("6. 多数据集补充验证", level=1)
    supplement_rows = [
        ["EmotionTalk", PRETTY_NAMES[emotiontalk_best["model_name"]], fmt(emotiontalk_best["accuracy"]), fmt(emotiontalk_best["macro_f1"])],
        ["Chinese_Multi-Emotion_Dialogue_Dataset", PRETTY_NAMES[johnson_best["model_name"]], fmt(johnson_best["accuracy"]), fmt(johnson_best["macro_f1"])],
        ["TIX007/chinese-sentiment", PRETTY_NAMES[tix_best["model_name"]], fmt(tix_best["accuracy"]), fmt(tix_best["macro_f1"])],
    ]
    add_table(doc, ["数据集", "最优模型", "ACC", "F1"], supplement_rows)
    doc.add_picture(str(multidataset_chart), width=Inches(6.3))

    doc.add_heading("7. 关键观察", level=1)
    doc.add_paragraph(
        "第一，Chinese-Emotion 在 EmotionTalk 和 Chinese_Multi-Emotion_Dialogue_Dataset 这两套更接近“中文对话情绪识别”的数据集上都排名第一，说明它的优势不是只来自单一 benchmark。"
    )
    doc.add_paragraph(
        "第二，TIX007/chinese-sentiment 上最优模型变为 Erlangshen-330M，说明通用短文本情感数据与真实对话情绪数据并不完全等价；因此 TIX 更适合作为补充压力测试，而不是主结论依据。"
    )
    doc.add_paragraph(
        "第三，在工程侧，Erlangshen-110M 仍然是较好的轻量备选；但如果优先考虑聊天/对话/问诊场景的识别能力，Chinese-Emotion 的证据更充分。"
    )

    doc.add_heading("8. 最终选型建议", level=1)
    doc.add_paragraph(
        "正式推荐模型仍为 Chinese-Emotion。原因是：一，它在主 benchmark EmotionTalk 上效果最好；二，它在补充的中文对话情绪数据集上仍然保持第一；三，它原生就是中文情绪分类模型，语义上比评论打分模型更贴近对话/问诊场景。"
    )
    doc.add_paragraph(
        "轻量备选模型建议为 Erlangshen-110M。原因是它在显存与时延上更适合部署，同时在多数据集测试中保持了相对稳定的中上表现。"
    )

    out_docx = out_dir / "中文文本模型比较与最终选型统一汇报.docx"
    doc.save(str(out_docx))

    print(f"[DONE] docx: {out_docx}")
    print(f"[DONE] summary: {out_dir / 'unified_text_benchmark_summary.csv'}")
    print(f"[DONE] chart1: {mapping_chart}")
    print(f"[DONE] chart2: {emotiontalk_chart}")
    print(f"[DONE] chart3: {multidataset_chart}")


if __name__ == "__main__":
    main()
