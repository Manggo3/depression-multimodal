import json
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DOCS = PROJECT_ROOT / "docs"
EXPERIMENTS = PROJECT_ROOT / "experiments" / "pose"
REPORTS = PROJECT_ROOT / "reports" / "pose_selection_unified"
OUT_DIR = EXPERIMENTS / "artifact_index"


def rel(path: Path) -> str:
    return str(path)


def section(name: str, items: List[Dict[str, str]]) -> Dict[str, object]:
    return {"name": name, "items": items}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sections = [
        section(
            "方案文档",
            [
                {"label": "姿态总方案", "path": rel(DOCS / "姿态情绪识别模型测试对比解决方案.md")},
                {"label": "阶段二接入清单", "path": rel(DOCS / "姿态阶段二接入清单.md")},
                {"label": "阶段三迁移准备清单", "path": rel(DOCS / "姿态阶段三迁移准备清单.md")},
            ],
        ),
        section(
            "阶段性状态",
            [
                {"label": "姿态总目标状态", "path": rel(EXPERIMENTS / "goal_status" / "pose_goal_status.md")},
                {"label": "姿态主线验证状态", "path": rel(EXPERIMENTS / "verification" / "pose_pipeline_verification.md")},
                {"label": "阶段三状态", "path": rel(EXPERIMENTS / "stage3_status" / "stage3_status.md")},
                {"label": "外部迁移就绪检查", "path": rel(EXPERIMENTS / "stage3_status" / "external_transfer_readiness.md")},
            ],
        ),
        section(
            "核心结果表",
            [
                {"label": "阶段一基线汇总", "path": rel(EXPERIMENTS / "pose_baseline_summary.csv")},
                {"label": "当前 backbone 主表", "path": rel(EXPERIMENTS / "pose_backbone_comparison_current.csv")},
                {"label": "Session5 repeated-seed 均值方差", "path": rel(EXPERIMENTS / "session5_repeated_seed_pilot" / "session5_repeated_seed_mean_std.csv")},
                {"label": "body-part repeated-seed 均值方差", "path": rel(EXPERIMENTS / "bodypart_ablation_repeated_seed" / "session5_bodypart_repeated_seed_mean_std.csv")},
                {"label": "warm-start dry-run 对照", "path": rel(EXPERIMENTS / "warmstart_dryrun_comparison.csv")},
            ],
        ),
        section(
            "统一汇报",
            [
                {"label": "统一汇报摘要", "path": rel(REPORTS / "pose_selection_summary.md")},
                {"label": "统一汇总表", "path": rel(REPORTS / "pose_selection_summary.csv")},
                {"label": "统一汇报 docx", "path": rel(REPORTS / "姿态情绪识别模型阶段性比较与主线建议.docx")},
            ],
        ),
        section(
            "关键图表",
            [
                {"label": "Kinematic backbone 对比", "path": rel(REPORTS / "pose_kinematic_scores.png")},
                {"label": "Session5 backbone 对比", "path": rel(REPORTS / "pose_session5_scores.png")},
                {"label": "Session5 稳定性", "path": rel(REPORTS / "pose_session5_stability.png")},
                {"label": "Session5 per-seed 趋势", "path": rel(REPORTS / "pose_session5_per_seed.png")},
                {"label": "Session5 body-part", "path": rel(REPORTS / "pose_session5_bodypart_ablation.png")},
                {"label": "warm-start delta", "path": rel(EXPERIMENTS / "stage3_status" / "warmstart_dryrun_deltas.png")},
            ],
        ),
        section(
            "关键脚本",
            [
                {"label": "AGCN 训练", "path": rel(PROJECT_ROOT / "src" / "pose" / "models" / "train_agcn.py")},
                {"label": "CTR-GCN 训练", "path": rel(PROJECT_ROOT / "src" / "pose" / "models" / "train_ctrgcn.py")},
                {"label": "warm-start 实验", "path": rel(PROJECT_ROOT / "scripts" / "run_pose_warmstart_experiment.py")},
                {"label": "外部迁移总控", "path": rel(PROJECT_ROOT / "scripts" / "run_pose_external_transfer_pipeline.py")},
                {"label": "主线验证", "path": rel(PROJECT_ROOT / "scripts" / "verify_pose_pipeline_status.py")},
            ],
        ),
    ]

    payload = {"sections": sections}
    json_path = OUT_DIR / "pose_artifact_index.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 姿态产物索引", ""]
    for sec in sections:
        lines.append(f"## {sec['name']}")
        lines.append("")
        for item in sec["items"]:
            p = Path(item["path"])
            status = "OK" if p.exists() else "MISSING"
            lines.append(f"- {item['label']}：`{item['path']}` [{status}]")
        lines.append("")

    md_path = OUT_DIR / "pose_artifact_index.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[DONE] json={json_path}")
    print(f"[DONE] md={md_path}")


if __name__ == "__main__":
    main()
