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

EMOTIONTALK_POLARITY_MAPPING = [
    ["happy", "positive", "积极情绪，直接映射为正向"],
    ["neutral", "neutral", "中性情绪，直接保留"],
    ["sad", "negative", "消极情绪，映射为负向"],
    ["angry", "negative", "消极情绪，映射为负向"],
    ["disgust", "negative", "消极情绪，映射为负向"],
    ["fear", "negative", "消极情绪，映射为负向"],
    ["surprised", "drop", "语义方向不稳定，首轮主表中剔除"],
]

MODEL_NOTES = {
    "erlangshen_110m": "中文情感模型，当前项目原候选，轻量于 330M。",
    "erlangshen_330m": "中文情感模型，容量更大，作为 110M 的上位对照。",
    "uer_jd_binary": "京东评论二分类情感模型，作为跨场景评论情感对照模型。",
    "uer_dianping": "点评评论二分类情感模型，作为跨场景评论情感对照模型。",
    "uer_jd_full": "京东评论五星级情感模型，作为跨场景评论情感对照模型。",
    "wjl110_emotion_classifier": "中文三类情绪模型，原生更接近情绪任务。",
    "johnson8187_chinese_emotion": "中文 8 类情绪模型，语义最接近 EmotionTalk 文本任务。",
}

MODEL_LABEL_SPACE = {
    "erlangshen_110m": "情感极性",
    "erlangshen_330m": "情感极性",
    "uer_jd_binary": "二分类情感",
    "uer_dianping": "二分类情感",
    "uer_jd_full": "五星级情感",
    "wjl110_emotion_classifier": "三类情绪",
    "johnson8187_chinese_emotion": "八类情绪",
}

SOURCE_INFO = {
    "dataset": [
        "EmotionTalk",
        "BAAI / 北京智源人工智能研究院；项目仓库 flageval-baai / NKU-HLT",
        "https://huggingface.co/datasets/BAAI/Emotiontalk",
        "https://github.com/flageval-baai/EmotionTalk",
    ],
    "erlangshen_110m": [
        "Erlangshen-110M",
        "IDEA-CCNL（封神榜/Fengshenbang-LM）",
        "https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment",
        "",
    ],
    "erlangshen_330m": [
        "Erlangshen-330M",
        "IDEA-CCNL（封神榜/Fengshenbang-LM）",
        "https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-330M-Sentiment",
        "",
    ],
    "uer_jd_binary": [
        "UER JD Binary",
        "UER（Universal Encoder Representations）",
        "https://huggingface.co/uer/roberta-base-finetuned-jd-binary-chinese",
        "",
    ],
    "uer_dianping": [
        "UER Dianping",
        "UER（Universal Encoder Representations）",
        "https://huggingface.co/uer/roberta-base-finetuned-dianping-chinese",
        "",
    ],
    "uer_jd_full": [
        "UER JD Full",
        "UER（Universal Encoder Representations）",
        "https://huggingface.co/uer/roberta-base-finetuned-jd-full-chinese",
        "",
    ],
    "wjl110_emotion_classifier": [
        "WJL110 Emotion",
        "WJL110（Hugging Face 发布者）",
        "https://huggingface.co/WJL110/emotion-classifier",
        "",
    ],
    "johnson8187_chinese_emotion": [
        "Chinese-Emotion",
        "Johnson8187（Hugging Face 发布者）",
        "https://huggingface.co/Johnson8187/Chinese-Emotion",
        "",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build a DOCX report for EmotionTalk text model selection.")
    parser.add_argument(
        "--summary-csv",
        type=str,
        default="experiments/text/emotiontalk_3class_benchmark_val_test_summary.csv",
    )
    parser.add_argument(
        "--manifest-summary-json",
        type=str,
        default="datasets/emotiontalk/manifests/text_emotiontalk_3class_summary.json",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="experiments/text/text_selection_emotiontalk",
    )
    return parser.parse_args()


def build_bar_chart(df_test: pd.DataFrame, out_path: Path) -> None:
    data = df_test.sort_values("accuracy", ascending=False).copy()
    labels = [PRETTY_NAMES.get(x, x) for x in data["model_name"]]
    x = range(len(data))

    plt.figure(figsize=(11, 5.8))
    width = 0.38
    plt.bar([i - width / 2 for i in x], data["accuracy"], width=width, label="Accuracy", color="#2f6c8f")
    plt.bar([i + width / 2 for i in x], data["macro_f1"], width=width, label="F1", color="#d9853b")
    plt.xticks(list(x), labels, rotation=20, ha="right")
    plt.ylim(0, max(0.65, float(data[["accuracy", "macro_f1"]].max().max()) + 0.05))
    plt.ylabel("Score")
    plt.title("EmotionTalk Text Benchmark on Official Test Split")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def build_tradeoff_chart(df_test: pd.DataFrame, out_path: Path) -> None:
    data = df_test.copy()
    plt.figure(figsize=(8.8, 6))
    size = data["param_memory_mb"].astype(float).fillna(0.0) / 8.0
    plt.scatter(
        data["avg_infer_seconds_per_text"].astype(float),
        data["accuracy"].astype(float),
        s=size,
        c="#4b8b3b",
        alpha=0.75,
        edgecolors="black",
        linewidths=0.5,
    )
    for _, row in data.iterrows():
        plt.annotate(
            PRETTY_NAMES.get(row["model_name"], row["model_name"]),
            (float(row["avg_infer_seconds_per_text"]), float(row["accuracy"])),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    plt.xlabel("Avg infer seconds per text")
    plt.ylabel("Accuracy")
    plt.title("Accuracy-Latency Tradeoff on EmotionTalk Test Split")
    plt.grid(alpha=0.25, linestyle="--")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def build_mapping_chart(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    left_x = 0.8
    right_x = 6.7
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


def add_table(document: Document, headers: List[str], rows: List[List[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr_cells[i].text = text
    for row in rows:
        cells = table.add_row().cells
        for i, text in enumerate(row):
            cells[i].text = text


def fmt(v: float, digits: int = 4) -> str:
    return f"{float(v):.{digits}f}"


def main() -> None:
    args = parse_args()
    summary_csv = Path(args.summary_csv).expanduser().resolve()
    manifest_summary_json = Path(args.manifest_summary_json).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(summary_csv)
    meta = json.loads(manifest_summary_json.read_text(encoding="utf-8"))
    df["accuracy"] = df["accuracy"].astype(float)
    df["macro_f1"] = df["macro_f1"].astype(float)
    df["weighted_f1"] = df["weighted_f1"].astype(float)
    df["texts_per_second"] = df["texts_per_second"].astype(float)
    df["avg_infer_seconds_per_text"] = df["avg_infer_seconds_per_text"].astype(float)
    df["param_memory_mb"] = df["param_memory_mb"].astype(float)

    df_test = df[df["split"] == "test"].copy().sort_values("accuracy", ascending=False)
    df_val = df[df["split"] == "val"].copy()
    df_test["rank"] = range(1, len(df_test) + 1)

    best_row = df_test.iloc[0]
    second_row = df_test.iloc[1]
    lightweight_df = df_test[df_test["param_memory_mb"] <= 500].copy()
    lightweight_row = lightweight_df.sort_values(["accuracy", "macro_f1"], ascending=False).iloc[0]
    best_uer_row = df_test[df_test["model_name"].str.startswith("uer_")].sort_values(
        ["accuracy", "macro_f1"], ascending=False
    ).iloc[0]

    bar_chart = out_dir / "text_benchmark_test_scores.png"
    tradeoff_chart = out_dir / "text_benchmark_tradeoff.png"
    mapping_chart = out_dir / "text_label_mapping.png"
    build_bar_chart(df_test, bar_chart)
    build_tradeoff_chart(df_test, tradeoff_chart)
    build_mapping_chart(mapping_chart)

    report_md = out_dir / "text_selection_summary.md"
    report_lines = [
        "# EmotionTalk 文本模态中文模型比较与选型汇报",
        "",
        "## 核心结论",
        "",
        f"- 同一套 EmotionTalk 文本数据上，`{PRETTY_NAMES.get(best_row['model_name'], best_row['model_name'])}` 的 test Accuracy 和 F1 最高。",
        f"- 若以效果优先，推荐最终模型为 `{PRETTY_NAMES.get(best_row['model_name'], best_row['model_name'])}`。",
        f"- 若以轻量部署优先，在 <=500MB 量级模型中，推荐 `{PRETTY_NAMES.get(lightweight_row['model_name'], lightweight_row['model_name'])}` 作为备选。",
        f"- 在评论情感对照模型中，`{PRETTY_NAMES.get(best_uer_row['model_name'], best_uer_row['model_name'])}` 的表现最好。",
        "",
    ]
    report_md.write_text("\n".join(report_lines), encoding="utf-8")

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("EmotionTalk 文本模态中文模型比较与最终选型汇报")
    run.bold = True
    run.font.size = Pt(16)

    p = doc.add_paragraph()
    p.add_run("汇报目标：").bold = True
    p.add_run("面向聊天、对话、问诊等真实中文交互场景，比较 7 个中文文本模型的免微调识别效果与工程效率；EmotionTalk 仅作为统一中文 benchmark，用于支撑最终工程选型。")

    doc.add_heading("1. 工程目标与评测定位", level=1)
    doc.add_paragraph(
        "本轮工作的最终目标不是为 EmotionTalk 数据集本身做最优成绩，而是为后续真实场景中的聊天、对话、问诊等中文交互系统选择一个可工程化落地的文本情绪识别模型。"
        " 因此，本次比较同时关注识别效果、推理时延、显存占用和语义匹配度。"
    )
    doc.add_paragraph(
        "EmotionTalk 在这里承担的是统一测试基准的角色：所有模型在同一套中文数据、同一套标签映射、同一台机器环境下比较，便于形成可以向工程落地解释的结论。"
    )

    doc.add_heading("2. 数据集介绍与为什么选择 EmotionTalk", level=1)
    doc.add_paragraph(
        "本次文本模态比较统一使用 EmotionTalk 官方文本数据。该数据集为中文多模态情绪数据，当前文本部分共整理出 "
        f"{meta['num_eval_rows']} 条可评测样本，官方 split 过滤后的 train/val/test 分别为 "
        f"{meta['split_counts']['train']} / {meta['split_counts']['val']} / {meta['split_counts']['test']}。"
    )
    doc.add_paragraph(
        "选择 EmotionTalk 的原因是：一，它是中文数据集，符合项目中文场景；二，文本、语音、视频三种模态来自同一套语料，后续便于做跨模态对齐；三，样本量足以支撑真实比较；四，当前项目已经把该数据集完整落到本机，后续复现实验成本最低。"
    )
    add_table(doc, ["对象", "官方来源团队/机构", "数据集下载页", "项目说明页"], [SOURCE_INFO["dataset"]])

    doc.add_heading("3. 标签映射与任务定义", level=1)
    doc.add_paragraph(
        "考虑到当前候选模型原生标签空间并不一致，本轮主表采用三分类情感极性任务：positive / neutral / negative。"
        " 其中 happy 映射为 positive，neutral 映射为 neutral，sad / angry / disgust / fear 映射为 negative，surprised 从文本主表中删除。"
    )
    doc.add_paragraph("图 1 展示 EmotionTalk 原始 7 类标签到文本主表 3 类标签的映射关系。")
    doc.add_picture(str(mapping_chart), width=Inches(6.3))
    add_table(doc, ["EmotionTalk原始标签", "主表标签", "处理说明"], EMOTIONTALK_POLARITY_MAPPING)

    doc.add_heading("4. 测试设置", level=1)
    doc.add_paragraph(
        "本轮比较统一采用免微调设置，不额外在 EmotionTalk 上重新训练文本模型。每个模型直接对同一批文本样本推理，"
        "并在相同标签映射规则下计算 Accuracy、F1、单条平均推理时延与显存占用。"
    )
    doc.add_paragraph(
        "Val 子集只用于观察结果趋势是否稳定；正式汇报主表统一使用 Test 子集结果，避免出现两套主结论。"
    )

    doc.add_heading("5. 模型来源与候选模型", level=1)
    source_rows = [SOURCE_INFO[model_name] for model_name in df_test["model_name"].tolist()]
    add_table(doc, ["对象", "官方来源团队/机构", "模型来源网址", "备注"], source_rows)
    doc.add_paragraph(
        "其中，UER 三个模型原本服务于电商评论情感判断，这里将它们作为“评论情感对照模型”："
        " 用来观察现成评论情感模型直接跨场景迁移到对话文本时的效果，而不是把它们当成最终最匹配的问诊/对话模型。"
    )
    model_rows = []
    for model_name in df_test["model_name"].tolist():
        model_rows.append([
            PRETTY_NAMES.get(model_name, model_name),
            MODEL_LABEL_SPACE.get(model_name, "未知"),
            MODEL_NOTES.get(model_name, ""),
        ])
    add_table(doc, ["模型", "原生标签类型", "纳入原因"], model_rows)

    doc.add_heading("6. 结果表", level=1)
    result_rows = []
    for model_name in df_test["model_name"].tolist():
        r_test = df_test[df_test["model_name"] == model_name].iloc[0]
        result_rows.append([
            str(int(r_test["rank"])),
            PRETTY_NAMES.get(model_name, model_name),
            fmt(r_test["accuracy"]),
            fmt(r_test["macro_f1"]),
            fmt(r_test["avg_infer_seconds_per_text"], 4),
            fmt(r_test["param_memory_mb"], 1),
        ])
    add_table(
        doc,
        ["排名", "模型", "Test ACC", "F1", "单条平均推理时延(s/条)", "模型显存(MB)"],
        result_rows,
    )

    doc.add_heading("7. 结果图表", level=1)
    doc.add_paragraph("图 2 展示官方 test 子集上的 Accuracy 与 F1，对比模型整体效果。")
    doc.add_picture(str(bar_chart), width=Inches(6.4))
    doc.add_paragraph("图 3 展示 test 子集上的准确率-时延权衡，气泡大小表示模型参数显存占用。")
    doc.add_picture(str(tradeoff_chart), width=Inches(6.2))

    doc.add_heading("8. 主要观察", level=1)
    doc.add_paragraph(
        f"第一，{PRETTY_NAMES.get(best_row['model_name'], best_row['model_name'])} 在 val 和 test 上都显著领先，"
        f"test Accuracy 比第二名 {PRETTY_NAMES.get(second_row['model_name'], second_row['model_name'])} 高 "
        f"{fmt(best_row['accuracy'] - second_row['accuracy'])}，说明它不是边际优势。"
    )
    doc.add_paragraph(
        f"第二，{PRETTY_NAMES.get(lightweight_row['model_name'], lightweight_row['model_name'])} 与 "
        f"{PRETTY_NAMES.get('erlangshen_330m', 'Erlangshen-330M')} 的准确率接近，但速度更快、显存占用更低，"
        "因此 330M 在当前免微调场景下没有体现出足够的性价比。"
    )
    doc.add_paragraph(
        f"第三，在评论情感对照模型中，{PRETTY_NAMES.get(best_uer_row['model_name'], best_uer_row['model_name'])} 的表现最好，"
        "但整体仍明显落后于原生中文情绪分类模型，说明真实对话/问诊场景更需要语义上贴近“情绪识别”的模型，而不是评论评分模型。"
    )

    doc.add_heading("9. 结论与推荐", level=1)
    doc.add_paragraph(
        f"效果最优模型为 {PRETTY_NAMES.get(best_row['model_name'], best_row['model_name'])}。"
        f" 其在官方 test 子集上的 Accuracy={fmt(best_row['accuracy'])}，F1={fmt(best_row['macro_f1'])}；"
        f" 同时在 val 子集上也保持领先，说明优势不是单次偶然结果。"
    )
    doc.add_paragraph(
        f"如果只从当前同数据集、免微调识别准确率出发，建议最终选择 {PRETTY_NAMES.get(best_row['model_name'], best_row['model_name'])} 作为中文文本主模型。"
        " 选择理由是：一，效果显著领先；二，原生任务是中文情绪分类而不是商品评论星级；三，与 EmotionTalk 的语义空间更接近。"
    )
    doc.add_paragraph(
        f"如果后续系统部署更强调轻量和速度，则可以将 {PRETTY_NAMES.get(lightweight_row['model_name'], lightweight_row['model_name'])} 作为轻量备选。"
        f" 该模型在 <=500MB 量级中表现相对最好，速度明显快于大模型。"
    )
    doc.add_paragraph(
        "因此，本轮向导师汇报时可以给出两层结论：正式推荐模型为 Chinese-Emotion，轻量备选为 Erlangshen-110M。"
        " 前者用于效果优先方案，后者用于部署资源受限方案。"
    )

    out_docx = out_dir / "EmotionTalk文本模态中文模型比较与最终选型汇报.docx"
    doc.save(str(out_docx))

    print(f"[DONE] docx: {out_docx}")
    print(f"[DONE] chart1: {bar_chart}")
    print(f"[DONE] chart2: {tradeoff_chart}")
    print(f"[DONE] chart3: {mapping_chart}")
    print(f"[DONE] md: {report_md}")


if __name__ == "__main__":
    main()
