import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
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

DATASET_INFO = {
    "emotiontalk": {
        "display": "EmotionTalk",
        "source": "https://huggingface.co/datasets/BAAI/Emotiontalk",
        "scenario": "中文多模态对话，主 benchmark",
        "task": "3类极性（由 7 类情绪映射）",
        "rows": 14404,
        "note": "与项目四模态主线一致，适合作为统一中文主测试集。",
    },
    "johnson_dialogue": {
        "display": "Chinese_Multi-Emotion_Dialogue_Dataset",
        "source": "https://huggingface.co/datasets/Johnson8187/Chinese_Multi-Emotion_Dialogue_Dataset",
        "scenario": "中文对话文本，辅助 benchmark",
        "task": "3类极性（由 8 类对话情绪映射）",
        "rows": 2714,
        "note": "更像日常对话文本，可补充验证模型是否只在 EmotionTalk 上有效。",
    },
    "tix_test": {
        "display": "TIX007/chinese-sentiment",
        "source": "https://huggingface.co/datasets/TIX007/chinese-sentiment",
        "scenario": "中文短文本情感，辅助压力测试",
        "task": "2类主导极性（由 6 类情绪映射后评测）",
        "rows": 1667,
        "note": "模板扩增生成，适合做补充，不适合替代主 benchmark。",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build multi-dataset text selection report.")
    parser.add_argument("--emotiontalk-csv", type=str, default="experiments/text/emotiontalk_3class_benchmark_val_test_summary.csv")
    parser.add_argument("--johnson-csv", type=str, default="experiments/text/johnson_dialogue_benchmark/text_benchmark_summary.csv")
    parser.add_argument("--tix-csv", type=str, default="experiments/text/tix_chinese_sentiment_benchmark_test/text_benchmark_summary.csv")
    parser.add_argument("--out-dir", type=str, default="experiments/text/text_selection_multidataset")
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


def build_dataset_chart(df: pd.DataFrame, out_path: Path) -> None:
    order = ["emotiontalk", "johnson_dialogue", "tix_test"]
    colors = {
        "Chinese-Emotion": "#1f6f8b",
        "Erlangshen-330M": "#d97b29",
        "Erlangshen-110M": "#5c8d3a",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), sharey=True)
    for ax, dataset_key in zip(axes, order):
        sub = df[df["dataset_key"] == dataset_key].copy().sort_values("accuracy", ascending=False).head(3)
        labels = [row["pretty_name"] for _, row in sub.iterrows()]
        vals = sub["accuracy"].tolist()
        bar_colors = [colors.get(x, "#888888") for x in labels]
        ax.bar(labels, vals, color=bar_colors)
        ax.set_title(DATASET_INFO[dataset_key]["display"])
        ax.set_ylim(0, 1.0)
        ax.tick_params(axis="x", rotation=18)
        ax.set_ylabel("Test ACC")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def build_rank_chart(df: pd.DataFrame, out_path: Path) -> None:
    pivot = df.pivot_table(index="pretty_name", columns="dataset_key", values="accuracy")
    pivot = pivot.loc[[PRETTY_NAMES[k] for k in PRETTY_NAMES if PRETTY_NAMES[k] in pivot.index]]
    plt.figure(figsize=(8.8, 5.6))
    for dataset_key in ["emotiontalk", "johnson_dialogue", "tix_test"]:
        plt.plot(pivot.index, pivot[dataset_key], marker="o", label=DATASET_INFO[dataset_key]["display"])
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy Across Three Chinese Text Benchmarks")
    plt.legend()
    plt.grid(alpha=0.25, linestyle="--")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    emotiontalk = pd.read_csv(args.emotiontalk_csv)
    emotiontalk = emotiontalk[emotiontalk["split"] == "test"].copy()
    emotiontalk["dataset_key"] = "emotiontalk"

    johnson = pd.read_csv(args.johnson_csv)
    johnson["dataset_key"] = "johnson_dialogue"

    tix = pd.read_csv(args.tix_csv)
    tix["dataset_key"] = "tix_test"

    combined = pd.concat([emotiontalk, johnson, tix], ignore_index=True)
    combined["pretty_name"] = combined["model_name"].map(PRETTY_NAMES)
    combined["dataset_name"] = combined["dataset_key"].map(lambda x: DATASET_INFO[x]["display"])
    combined["accuracy"] = combined["accuracy"].astype(float)
    combined["macro_f1"] = combined["macro_f1"].astype(float)
    combined["avg_infer_seconds_per_text"] = combined["avg_infer_seconds_per_text"].astype(float)
    combined["param_memory_mb"] = combined["param_memory_mb"].astype(float)
    combined.to_csv(out_dir / "multidataset_text_benchmark_summary.csv", index=False, encoding="utf-8-sig")

    best_by_dataset = combined.sort_values(["dataset_key", "accuracy", "macro_f1"], ascending=[True, False, False]).groupby("dataset_key").head(1)
    dataset_chart = out_dir / "dataset_top_models.png"
    rank_chart = out_dir / "dataset_model_trends.png"
    build_dataset_chart(combined, dataset_chart)
    build_rank_chart(combined, rank_chart)

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("中文文本模型多数据集比较与最终选型补充汇报")
    run.bold = True
    run.font.size = Pt(16)

    doc.add_paragraph(
        "本补充汇报的目的，是在 EmotionTalk 之外，再引入两个中文文本数据集，降低“单一数据集结论”的风险，进一步支持文本模态的工程选型。"
    )

    doc.add_heading("1. 补充数据集设计", level=1)
    rows = []
    for key in ["emotiontalk", "johnson_dialogue", "tix_test"]:
        info = DATASET_INFO[key]
        rows.append([
            info["display"],
            info["scenario"],
            info["task"],
            str(info["rows"]),
            info["source"],
            info["note"],
        ])
    add_table(doc, ["数据集", "场景定位", "本次评测任务", "评测样本数", "来源网址", "说明"], rows)

    doc.add_heading("2. 结果总览", level=1)
    result_rows = []
    for key in ["emotiontalk", "johnson_dialogue", "tix_test"]:
        sub = combined[combined["dataset_key"] == key].sort_values(["accuracy", "macro_f1"], ascending=False)
        top = sub.iloc[0]
        second = sub.iloc[1]
        result_rows.append([
            DATASET_INFO[key]["display"],
            top["pretty_name"],
            fmt(top["accuracy"]),
            fmt(top["macro_f1"]),
            second["pretty_name"],
            fmt(top["accuracy"] - second["accuracy"]),
        ])
    add_table(doc, ["数据集", "最优模型", "ACC", "F1", "第二名", "领先幅度"], result_rows)

    doc.add_paragraph("图 1 展示三个数据集上各自表现最好的前三个模型。")
    doc.add_picture(str(dataset_chart), width=Inches(6.5))
    doc.add_paragraph("图 2 展示同一批模型在三套中文数据集上的准确率变化趋势。")
    doc.add_picture(str(rank_chart), width=Inches(6.3))

    doc.add_heading("3. 关键观察", level=1)
    doc.add_paragraph(
        "第一，Chinese-Emotion 在 EmotionTalk 和 Chinese_Multi-Emotion_Dialogue_Dataset 这两套更接近“对话情绪识别”的中文数据上都显著领先，说明它的优势并非只来自单一数据集。"
    )
    doc.add_paragraph(
        "第二，TIX007/chinese-sentiment 上最优模型变为 Erlangshen-330M，这说明通用短文本情感数据与真实对话情绪数据并不完全等价，数据集场景会明显影响排序。"
    )
    doc.add_paragraph(
        "第三，TIX 数据集本身以模板扩增为主，更适合做补充压力测试，不应替代 EmotionTalk 与 Johnson 这类更贴近真实对话语料的数据集。"
    )

    doc.add_heading("4. 最终选型建议", level=1)
    doc.add_paragraph(
        "如果最终应用场景是聊天、对话、问诊等中文交互系统，则建议仍以 Chinese-Emotion 作为文本主模型。原因是：它在两套更贴近对话场景的数据集上都排名第一，而不是只在单一 benchmark 上领先。"
    )
    doc.add_paragraph(
        "如果后续需要额外考虑轻量部署，则 Erlangshen-110M 仍可作为低成本备选；如果只看通用短文本情感分类，Erlangshen-330M 在 TIX 上表现更强，但这不足以推翻面向对话场景的最终选型。"
    )

    out_docx = out_dir / "中文文本模型多数据集比较与最终选型补充汇报.docx"
    doc.save(str(out_docx))

    print(f"[DONE] summary: {out_dir / 'multidataset_text_benchmark_summary.csv'}")
    print(f"[DONE] docx: {out_docx}")
    print(f"[DONE] chart1: {dataset_chart}")
    print(f"[DONE] chart2: {rank_chart}")


if __name__ == "__main__":
    main()
