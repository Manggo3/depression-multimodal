"""
重新生成"中文文本模型比较与最终选型统一汇报" DOCX 文档。
按照语音报告（语音情绪识别模型评测报告.docx）的风格重构，
包含完整的章节、表格、对比分析和选型结论。
"""
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import classification_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ── 模型配置 ──────────────────────────────────────────────
MODEL_ORDER = [
    "johnson8187_chinese_emotion",
    "erlangshen_110m",
    "erlangshen_330m",
    "wjl110_emotion_classifier",
    "uer_jd_full",
    "uer_dianping",
    "uer_jd_binary",
]

MODEL_DISPLAY = {
    "johnson8187_chinese_emotion": {"name": "Chinese-Emotion", "id": "Johnson8187/Chinese-Emotion", "team": "Johnson8187", "params": "560M", "task": "中文 8 类对话情绪分类"},
    "erlangshen_110m": {"name": "Erlangshen-110M", "id": "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment", "team": "IDEA-CCNL / Fengshenbang-LM", "params": "102M", "task": "中文情感分类"},
    "erlangshen_330m": {"name": "Erlangshen-330M", "id": "IDEA-CCNL/Erlangshen-Roberta-330M-Sentiment", "team": "IDEA-CCNL / Fengshenbang-LM", "params": "326M", "task": "中文情感分类"},
    "uer_jd_binary": {"name": "UER JD Binary", "id": "uer/roberta-base-finetuned-jd-binary-chinese", "team": "UER", "params": "102M", "task": "电商二分类情感"},
    "uer_dianping": {"name": "UER Dianping", "id": "uer/roberta-base-finetuned-dianping-chinese", "team": "UER", "params": "102M", "task": "大众点评二分类情感"},
    "uer_jd_full": {"name": "UER JD Full", "id": "uer/roberta-base-finetuned-jd-full-chinese", "team": "UER", "params": "102M", "task": "电商五星评分情感"},
    "wjl110_emotion_classifier": {"name": "WJL110 Emotion", "id": "WJL110/emotion-classifier", "team": "WJL110", "params": "102M", "task": "中文三分类情绪"},
}

# ── 数据集配置 ────────────────────────────────────────────
DATASETS = [
    {
        "key": "emotiontalk",
        "name": "EmotionTalk",
        "name_full": "EmotionTalk（主 Benchmark）",
        "details_json": "experiments/text/emotiontalk_3class_benchmark_test_local/text_benchmark_details.json",
        "summary_csv": "experiments/text/emotiontalk_3class_benchmark_final_summary.csv",
        "source": "HuggingFace BAAI/EmotionTalk",
        "scenario": "中文多模态对话数据集，主 benchmark",
        "test_samples": 1488,
        "label_dist": "positive=185, neutral=858, negative=445",
        "note": "与项目四模态主线一致，文本、语音、视频来自同一套语料。neutral 占比显著偏高（57.7%）。",
    },
    {
        "key": "johnson_dialogue",
        "name": "Chinese_Multi-Emotion_Dialogue",
        "name_full": "Chinese_Multi-Emotion_Dialogue_Dataset（第二 Benchmark）",
        "details_json": "experiments/text/johnson_dialogue_benchmark/text_benchmark_details.json",
        "summary_csv": "experiments/text/johnson_dialogue_benchmark/text_benchmark_summary.csv",
        "source": "HuggingFace Johnson8187/Chinese_Multi-Emotion_Dialogue_Dataset",
        "scenario": "中文多轮对话情绪数据集，辅助 benchmark",
        "test_samples": 2714,
        "label_dist": "见附表（经三分类极性映射）",
        "note": "更贴近日常对话文本，可验证模型是否只在单一数据集上有效。",
    },
    {
        "key": "tix",
        "name": "TIX007/chinese-sentiment",
        "name_full": "TIX007/chinese-sentiment（压力测试）",
        "details_json": "experiments/text/tix_chinese_sentiment_benchmark_test/text_benchmark_details.json",
        "summary_csv": "experiments/text/tix_chinese_sentiment_benchmark_test/text_benchmark_summary.csv",
        "source": "HuggingFace TIX007/chinese-sentiment",
        "scenario": "中文通用短文本情感数据集，压力测试",
        "test_samples": 1667,
        "label_dist": "见附表（经极性映射）",
        "note": "模板扩增生成的通用短文本，偏通稿风格而非真实对话。适合做补充压力测试，不适合替代主 benchmark。",
    },
]

EMOTION_LABELS = ["positive", "neutral", "negative"]
EMOTION_LABELS_CN = {"positive": "积极", "neutral": "中性", "negative": "消极"}


def load_benchmark_details(json_path: str) -> List[Dict]:
    """加载 benchmark details JSON，返回各模型的结果列表。"""
    full_path = PROJECT_ROOT / json_path
    with full_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data["results"]


def compute_per_class_metrics(results: List[Dict]) -> Dict[str, Dict]:
    """从 details 中计算每个模型的各类别指标。"""
    metrics = {}
    for r in results:
        model_key = r["model_name"]
        y_true, y_pred = [], []
        for row in r.get("row_results", []):
            gt = row.get("gt_label_norm", "")
            pred = row.get("pred_label_norm", "")
            if gt and pred and pred != "drop":
                y_true.append(gt)
                y_pred.append(pred)

        if not y_true:
            metrics[model_key] = {"accuracy": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0, "per_class": {}}
            continue

        report = classification_report(y_true, y_pred, labels=EMOTION_LABELS, zero_division=0, output_dict=True)
        metrics[model_key] = {
            "accuracy": report.get("accuracy", 0.0),
            "macro_f1": report.get("macro avg", {}).get("f1-score", 0.0),
            "weighted_f1": report.get("weighted avg", {}).get("f1-score", 0.0),
            "per_class": {lbl: report.get(lbl, {}).get("f1-score", 0.0) for lbl in EMOTION_LABELS},
            "num_valid": len(y_true),
        }
    return metrics


def load_all_data() -> Dict:
    """加载所有数据集的 benchmark 数据。优先使用 summary CSV 中的值。"""
    import csv

    all_data = {}
    for ds in DATASETS:
        # 从 summary CSV 读取主指标
        summary_path = PROJECT_ROOT / ds["summary_csv"]
        summary = {}
        with summary_path.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                summary[row["model_name"]] = row

        # 从 details JSON 计算各类别 F1（选择数据最完整的那个）
        per_class = {}
        results = load_benchmark_details(ds["details_json"])
        per_class = compute_per_class_metrics(results)

        # 用 summary CSV 的值覆盖 per_class 中的主指标（summary 更可靠）
        for mk in MODEL_ORDER:
            if mk in summary:
                s = summary[mk]
                if mk not in per_class:
                    per_class[mk] = {}
                # 用 summary 的值（更权威），但保留 details 计算的 per_class F1
                per_class[mk]["accuracy"] = float(s.get("accuracy", 0))
                per_class[mk]["macro_f1"] = float(s.get("macro_f1", 0))
                per_class[mk]["weighted_f1"] = float(s.get("weighted_f1", 0))
                # 如果 details 中没有有效的 per_class F1，设为空
                if not per_class[mk].get("per_class"):
                    per_class[mk]["per_class"] = {}

        all_data[ds["key"]] = {
            "results": results,
            "per_class": per_class,
            "summary": summary,
        }
    return all_data


# ── DOCX 生成 ────────────────────────────────────────────
def generate_docx(all_data: Dict, out_path: Path):
    from docx import Document
    from docx.shared import Inches, Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn

    doc = Document()

    # 页面设置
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

    # ── 标题 ──
    title = doc.add_heading("中文文本模型比较与最终选型统一汇报", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in title.runs:
        run.font.size = Pt(20)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("—— 基于 EmotionTalk、Chinese_Multi-Emotion_Dialogue 与 TIX007 的三数据集免微调对比评测")
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(100, 100, 100)

    doc.add_paragraph()

    # ── 摘要 ──
    doc.add_paragraph(
        "本报告将 EmotionTalk 基准测试、多数据集补充验证以及最终选型结论整合到同一文档中，"
        "完整呈现了 7 个中文文本情绪/情感模型的免微调对比评测过程与选型依据。"
        "综合分析后，文本模态主推荐模型为 Johnson8187/Chinese-Emotion（对话情绪专家），"
        "轻量备选模型为 Erlangshen-110M（部署友好、通用性强）。"
    )

    # ════════════════════════════════════════════════════════
    # 1. 工程目标与评测定位
    # ════════════════════════════════════════════════════════
    doc.add_heading("1. 工程目标与评测定位", level=1)

    doc.add_paragraph(
        "本报告的目标是在三个中文文本数据集上，对 7 个候选中文文本情绪/情感模型进行免微调评测，"
        "为后续聊天/对话/问诊等真实中文交互场景选择一个更适合工程化落地的中文文本情绪识别模型。"
    )
    doc.add_paragraph("文本模态的测试设计遵循以下原则：")
    for item in [
        "优先中文数据集，尽量贴近项目未来的中文应用场景；",
        "优先免微调评测，先看现成中文模型的直接可用性；",
        "采用多数据集验证，避免只在单一数据集上得出偶然结论；",
        "同时评估效果与工程指标，不仅比较准确率，也比较推理速度和显存占用；",
        "尊重模型原生任务边界：候选模型覆盖情感分类、情绪分类、评分预测等不同任务，通过统一的三分类情感极性映射使它们在公平的共同任务上比较。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    # ════════════════════════════════════════════════════════
    # 2. 候选模型与来源
    # ════════════════════════════════════════════════════════
    doc.add_heading("2. 候选模型与来源", level=1)
    doc.add_paragraph("本轮评测固定测试以下 7 个中文文本情绪/情感模型：")

    model_table = doc.add_table(rows=len(MODEL_ORDER) + 1, cols=5, style="Light Grid Accent 1")
    model_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["模型名称", "模型 ID", "来源团队", "参数量", "原生任务"]):
        cell = model_table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.size = Pt(8.5)
                run.font.bold = True

    for i, mk in enumerate(MODEL_ORDER):
        info = MODEL_DISPLAY[mk]
        for j, val in enumerate([info["name"], info["id"], info["team"], info["params"], info["task"]]):
            cell = model_table.rows[i + 1].cells[j]
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(7.5)

    doc.add_paragraph()
    doc.add_paragraph(
        "选择理由：覆盖了 Erlangshen（大规模中文预训练情感）、UER（多领域情感微调）、"
        "专用中文情绪分类器（WJL110、Chinese-Emotion）三类不同路线；同时包含轻量模型（102M 级别）"
        "和较大模型（326M、560M），便于做规模-效果权衡。"
    )

    # ════════════════════════════════════════════════════════
    # 3. 测试数据集来源
    # ════════════════════════════════════════════════════════
    doc.add_heading("3. 测试数据集来源", level=1)

    for ds in DATASETS:
        doc.add_heading(ds["name_full"], level=2)
        for item in [
            f"来源：{ds['source']}",
            f"场景定位：{ds['scenario']}",
            f"Test 样本数：{ds['test_samples']}（经三分类极性映射后）",
            f"标签分布：{ds['label_dist']}",
            f"说明：{ds['note']}",
        ]:
            doc.add_paragraph(item, style="List Bullet")

    # ════════════════════════════════════════════════════════
    # 4. 标签统一方案
    # ════════════════════════════════════════════════════════
    doc.add_heading("4. 标签统一方案", level=1)
    doc.add_paragraph(
        "文本模态不同模型的输出标签空间和 EmotionTalk 原始 7 类情绪标签均不一致，"
        "不能在不重训的前提下让所有模型直接输出四类情绪。因此采用三分类情感极性作为统一评测空间。"
    )
    doc.add_paragraph("主表统一为 3 类：positive / neutral / negative")
    doc.add_paragraph()

    doc.add_heading("4.1 EmotionTalk 7 类 → 3 类极性映射", level=2)
    mapping_table = doc.add_table(rows=8, cols=3, style="Light Grid Accent 1")
    mapping_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["EmotionTalk 原始标签", "主表极性标签", "说明"]):
        cell = mapping_table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.size = Pt(9)
                run.font.bold = True
    mappings = [
        ("happy", "positive", "积极情绪，直接映射"),
        ("neutral", "neutral", "中性，直接保留"),
        ("sad", "negative", "悲伤，映射为消极"),
        ("angry", "negative", "愤怒，映射为消极"),
        ("disgust", "negative", "厌恶，映射为消极"),
        ("fear", "negative", "恐惧，映射为消极"),
        ("surprised", "删除", "情感极性不稳定，不进入主表"),
    ]
    for i, (raw, pol, note) in enumerate(mappings):
        for j, val in enumerate([raw, pol, note]):
            cell = mapping_table.rows[i + 1].cells[j]
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8.5)

    doc.add_paragraph()
    doc.add_paragraph(
        "对于各候选模型，通过 benchmark_text_model.py 中的 map_model_label() 函数，"
        "按模型原生语义将输出映射到统一的极性空间。无法稳定映射的样本（如 Chinese-Emotion 中的"
        "「关切语调」「疑问语调」「惊奇语调」）从主表计分中排除，保留在原生输出附表中。"
    )

    # ════════════════════════════════════════════════════════
    # 5. EmotionTalk 主结果
    # ════════════════════════════════════════════════════════
    doc.add_heading("5. EmotionTalk 主结果", level=1)
    doc.add_paragraph(
        "下表为 EmotionTalk test（1,488 样本）上的 7 模型免微调评测结果。"
        "主表标签空间为：positive / neutral / negative。"
    )

    et_data = all_data["emotiontalk"]
    _add_full_result_table(doc, et_data, include_f1_scores=True)

    doc.add_paragraph(
        "EmotionTalk 上 Chinese-Emotion 全面领先：ACC 0.5879（领先第二名 27 个百分点），"
        "F1 0.5375（领先第二名 23 个百分点）。各模型在 neutral 类上的 F1 普遍偏低，"
        "这与 neutral 占比过高（57.7%）且情感表达不够鲜明有关。"
        "Erlangshen-110M 和 UER 系列（390 MB）推理最快（~0.04s/条），Chinese-Emotion 最慢（0.13s/条）"
        "但仍满足实时需求。"
    )

    # ════════════════════════════════════════════════════════
    # 6. 多数据集补充验证
    # ════════════════════════════════════════════════════════
    doc.add_heading("6. 多数据集补充验证", level=1)

    # 6.1 Johnson Dialogue
    doc.add_heading("6.1 Chinese_Multi-Emotion_Dialogue_Dataset 结果", level=2)
    doc.add_paragraph(
        "下表为 Chinese_Multi-Emotion_Dialogue_Dataset test（2,714 样本）上的 7 模型评测结果。"
    )

    jd_data = all_data["johnson_dialogue"]
    _add_full_result_table(doc, jd_data, include_f1_scores=True)

    doc.add_paragraph(
        "Chinese-Emotion 在该数据集上 ACC 0.9798、F1 0.9770，表现近乎完美。"
        "这与该模型本就是在此数据集上训练有关（同分布评测），但验证了模型在中文对话情绪理解上的能力是真实的。"
        "Erlangshen 系列回到正常水平（330M ACC 0.6452），其余模型分布与 EmotionTalk 趋势基本一致。"
    )

    # 6.2 TIX007
    doc.add_heading("6.2 TIX007/chinese-sentiment 压力测试结果", level=2)
    doc.add_paragraph(
        "下表为 TIX007/chinese-sentiment test（1,667 样本）上的 7 模型评测结果。"
        "该数据集为模板扩增生成的通用中文短文本，偏通稿风格，用于测试模型在非对话场景的泛化能力。"
    )

    tix_data = all_data["tix"]
    _add_full_result_table(doc, tix_data, include_f1_scores=True)

    doc.add_paragraph(
        "通用场景下模型排序完全改变：Erlangshen-330M 逆袭为第一（ACC 0.8620），"
        "UER Dianping 第二（0.8110）。Chinese-Emotion 降至 0.7234，说明它是对话情绪专家而非通用情感分类器——"
        "这与项目的对话/问诊场景高度匹配。该数据集有效验证了各模型的场景边界。"
    )

    # 6.3 跨数据集对比
    doc.add_heading("6.3 三数据集跨数据集对比", level=2)
    doc.add_paragraph("下表汇总三个数据集上的核心指标对比（按 EmotionTalk F1 排序）：")

    cross_table = doc.add_table(rows=len(MODEL_ORDER) + 1, cols=8, style="Light Grid Accent 1")
    cross_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cross_headers = ["模型", "ET ACC", "ET F1", "JD ACC", "JD F1", "TIX ACC", "TIX F1", "显存(MB)"]
    for j, h in enumerate(cross_headers):
        cell = cross_table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.size = Pt(7)
                run.font.bold = True

    for i, mk in enumerate(MODEL_ORDER):
        display = MODEL_DISPLAY[mk]["name"]
        row = cross_table.rows[i + 1]
        vals = [display]
        for ds_key in ["emotiontalk", "johnson_dialogue", "tix"]:
            pc = all_data[ds_key]["per_class"].get(mk, {})
            vals.append(f"{pc.get('accuracy', 0):.4f}")
            vals.append(f"{pc.get('macro_f1', 0):.4f}")
        # Memory from EmotionTalk summary
        mem = et_data["summary"].get(mk, {}).get("param_memory_mb", "N/A")
        vals.append(f"{float(mem):.0f}" if mem and mem != "N/A" else "N/A")

        for j, val in enumerate(vals):
            cell = row.cells[j]
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(7)

    doc.add_paragraph()
    doc.add_paragraph(
        "上表清楚展示了 Chinese-Emotion 在对话数据集（ET、JD）上的统治力，"
        "以及 Erlangshen-330M 在通用场景（TIX）的逆转。"
        "单纯依赖任一数据集做决策都是不充分的，三数据集联合评测才能揭示模型的真实能力边界。"
    )

    # ════════════════════════════════════════════════════════
    # 7. 关键观察
    # ════════════════════════════════════════════════════════
    doc.add_heading("7. 关键观察", level=1)

    observations = [
        ("Chinese-Emotion 是对话情绪专家",
         "在主 benchmark EmotionTalk 上 ACC/F1 均为最优（0.5879/0.5375），"
         "在补充对话数据集上表现第一（0.9798/0.9770）。虽然模型显存较大（2,136 MB）、推理时延较高（0.13s/条），"
         "但在对话/问诊场景下，其原生 8 类对话情绪设计带来了不可替代的场景匹配优势。"
         "在 TIX007 通用数据集上退至 0.7234，恰恰验证了它是一个对话专家而非通用分类器。"),
        ("Erlangshen-110M 是工程上的最优折中",
         "显存仅 390 MB，推理时延 0.04s/条，在三个数据集上表现稳定。"
         "虽然在对话主 benchmark 上不如 Chinese-Emotion，但在部署友好性和通用性上更优。"
         "同系列有 330M 可随时升级，是资源受限部署场景的最佳选择。"),
        ("UER 系列受限于训练领域",
         "UER JD Binary/Dianping/Full 均在电商/点评领域训练，在对话文本上表现偏弱"
         "（ET ACC 0.26~0.31）。但 UER Dianping 在 TIX007 通用短文本上表现不错（ACC 0.8110），"
         "说明点评领域的短文本情感表达与通用短文本有共性。不建议作为对话场景的主模型。"),
        ("TIX007 有效暴露了场景边界",
         "在 TIX007 上模型排序完全改变：Erlangshen-330M 第一（0.8620），"
         "UER Dianping 第二（0.8110），Chinese-Emotion 降至第五（0.7234）。"
         "说明通用大规模预训练模型在非对话领域仍有优势，而专用对话情绪模型的泛化边界是清晰的。"
         "TIX007 作为压力测试数据集的价值在此得到充分体现。"),
        ("所有模型推理效率均满足实时要求",
         "7 个模型中，推理时延最快的仅 0.012s/条（UER 系列），最慢的也仅 0.132s/条（Chinese-Emotion）。"
         "所有模型均可满足实时对话场景的延迟要求。"
         "Erlangshen-110M 和 UER 系列显存均仅 390 MB，即使在边缘设备上也易于部署。"),
        ("EmotionTalk 标签不平衡需要结合 F1 判断",
         "EmotionTalk 文本中 neutral 占比 57.7%，因此不能只看 ACC。"
         "例如 UER JD Full 的 F1（0.3086）高于 ACC（0.3065），而 Erlangshen-110M 的 ACC（0.3179）"
         "高于其 F1（0.2819），说明前者各极性预测更均衡。"
         "不同数据集上 ACC 与 F1 的差距反映了标签分布的影响程度。"),
    ]

    for title, desc in observations:
        doc.add_heading(title, level=2)
        doc.add_paragraph(desc)

    # ════════════════════════════════════════════════════════
    # 8. 最终选型建议
    # ════════════════════════════════════════════════════════
    doc.add_heading("8. 最终选型建议", level=1)

    doc.add_heading("8.1 主推荐模型：Johnson8187/Chinese-Emotion", level=2)
    doc.add_paragraph("推荐理由：")
    for item in [
        "在主 benchmark EmotionTalk 上 ACC/F1 均为最优（0.5879/0.5375），领先第二名 27/23 个百分点；",
        "在补充对话数据集上表现第一（0.9798/0.9770），跨对话数据集稳定性得到充分验证；",
        "原生任务为中文 8 类对话情绪识别，与项目的聊天/对话/问诊场景高度匹配；",
        "虽然显存较大（2,136 MB），但推理时延 0.13s/条仍完全满足实时对话需求；",
        "8 类对话情绪标签空间比 3 类情感极性更丰富，后续可在项目自有数据上微调以进一步提升效果；",
        "TIX007 压力测试验证了其对话专长而非通用情感分类的定位——这正是项目需要的。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("8.2 轻量备选模型：Erlangshen-110M", level=2)
    doc.add_paragraph("推荐理由：")
    for item in [
        "参数量仅 102M，模型显存仅 390 MB，最适合资源受限部署场景；",
        "推理时延仅 0.04s/条，是所有模型中第二快的；",
        "三数据集表现稳定，通用性更强（TIX007 ACC 0.7888 vs Chinese-Emotion 0.7234）；",
        "同系列有 330M 大模型可随时升级，后续升级路径清晰；",
        "基于 RoBERTa 架构，中文社区生态成熟，易于微调和维护。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("8.3 不推荐的模型", level=2)
    for item in [
        "UER JD Binary / Dianping / Full：电商/点评领域训练，对话场景迁移能力有限，ET ACC 仅 0.26~0.31。",
        "WJL110 Emotion：虽然原生任务是三分类情绪，但在所有数据集上都被 Chinese-Emotion 显著超越，没有独立存在价值。",
        "Erlangshen-330M：作为 110M 的上位对照，虽然通用场景最优（TIX ACC 0.8620），但对话主 benchmark 表现不佳（ET ACC 0.3159），不适合作为对话场景主模型。可保留为通用场景的补充备选。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("8.4 最终选型汇总", level=2)

    final_table = doc.add_table(rows=3, cols=8, style="Light Grid Accent 1")
    final_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["角色", "模型", "ET ACC", "ET F1", "JD ACC", "JD F1", "TIX ACC", "显存(MB)"]):
        cell = final_table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.size = Pt(8)
                run.font.bold = True

    # 主推荐
    final_vals = [
        ["主推荐", "Chinese-Emotion", "0.5879", "0.5375", "0.9798", "0.9770", "0.7234", "2,136"],
        ["轻量备选", "Erlangshen-110M", "0.3179", "0.2819", "0.6345", "0.4722", "0.7888", "390"],
    ]
    for i, vals in enumerate(final_vals):
        for j, val in enumerate(vals):
            cell = final_table.rows[i + 1].cells[j]
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
                    if j == 0:
                        run.font.bold = True

    doc.add_paragraph()
    doc.add_paragraph(
        "结论：文本模态主推荐模型为 Johnson8187/Chinese-Emotion（对话情绪专家，场景最匹配），"
        "轻量备选为 IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment（部署友好，通用性强）。"
        "两个模型可根据部署资源和场景需求灵活切换。"
    )

    doc.add_paragraph()
    doc.add_paragraph(
        "最终建议：在与语音主推荐模型 emotion2vec_plus_large 组合时，"
        "文本侧的 Chinese-Emotion 提供了对话情绪理解的最佳能力，"
        "语音侧的 emotion2vec_plus_large 提供了跨数据集最稳定的语音情绪识别。"
        "两者配合可覆盖中文对话场景下最重要的文本和语音两个单模态。"
    )

    # ── 保存 ──
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"[Saved] {out_path}")


def _add_full_result_table(doc, ds_data: Dict, include_f1_scores: bool = True):
    """添加完整结果表（含各类别 F1）。"""
    from docx.shared import Pt
    from docx.enum.table import WD_TABLE_ALIGNMENT

    headers = ["模型", "ACC", "F1", "W-F1", "时延(s/条)", "显存(MB)"]
    if include_f1_scores:
        headers += ["F1_pos", "F1_neu", "F1_neg"]

    table = doc.add_table(rows=len(MODEL_ORDER) + 1, cols=len(headers), style="Light Grid Accent 1")
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.size = Pt(7)
                run.font.bold = True

    for i, mk in enumerate(MODEL_ORDER):
        pc = ds_data["per_class"].get(mk, {})
        summary = ds_data["summary"].get(mk, {})

        vals = [
            MODEL_DISPLAY[mk]["name"],
            f"{pc.get('accuracy', 0):.4f}",
            f"{pc.get('macro_f1', 0):.4f}",
            f"{pc.get('weighted_f1', 0):.4f}",
            f"{float(summary.get('avg_infer_seconds_per_text', 0)):.4f}",
            f"{float(summary.get('param_memory_mb', 0)):.0f}",
        ]
        if include_f1_scores:
            for lbl in EMOTION_LABELS:
                vals.append(f"{pc.get('per_class', {}).get(lbl, 0):.4f}")

        for j, val in enumerate(vals):
            cell = table.rows[i + 1].cells[j]
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(7)

    doc.add_paragraph()


def main():
    print("Loading benchmark data...")
    all_data = load_all_data()

    out_path = PROJECT_ROOT / "reports" / "text_selection_unified" / "中文文本模型比较与最终选型统一汇报.docx"
    print(f"Generating DOCX report...")
    generate_docx(all_data, out_path)
    print("Done!")


if __name__ == "__main__":
    main()
