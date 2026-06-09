import csv
import json
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
POSE_ROOT = PROJECT_ROOT / "experiments" / "pose"
REPORT_ROOT = PROJECT_ROOT / "reports" / "pose_selection_unified"
DOCS_ROOT = PROJECT_ROOT / "docs"
OUT_DIR = POSE_ROOT / "verification"


REQUIRED_FILES = {
    "phase1_baseline": POSE_ROOT / "pose_baseline_summary.csv",
    "phase2_backbone": POSE_ROOT / "pose_backbone_comparison_current.csv",
    "phase2_repeated": POSE_ROOT / "session5_repeated_seed_pilot" / "session5_repeated_seed_mean_std.csv",
    "phase2_bodypart": POSE_ROOT / "bodypart_ablation_repeated_seed" / "session5_bodypart_repeated_seed_mean_std.csv",
    "phase3_status": POSE_ROOT / "stage3_status" / "stage3_status.json",
    "phase3_readiness": POSE_ROOT / "stage3_status" / "external_transfer_readiness.json",
    "goal_status": POSE_ROOT / "goal_status" / "pose_goal_status.json",
    "unified_summary": REPORT_ROOT / "pose_selection_summary.csv",
    "unified_docx": REPORT_ROOT / "姿态情绪识别模型阶段性比较与主线建议.docx",
    "plan_doc": DOCS_ROOT / "姿态情绪识别模型测试对比解决方案.md",
    "stage3_doc": DOCS_ROOT / "姿态阶段三迁移准备清单.md",
}


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_required_files() -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    for key, path in REQUIRED_FILES.items():
        out[key] = {
            "path": str(path),
            "exists": path.exists(),
            "size": path.stat().st_size if path.exists() else 0,
        }
    return out


def verify_semantics() -> Dict[str, object]:
    checks: Dict[str, object] = {}

    repeated_rows = read_csv_rows(REQUIRED_FILES["phase2_repeated"])
    repeated_models = {r["model_name"] for r in repeated_rows}
    checks["repeated_seed_models_ok"] = repeated_models == {"AGCN", "CTR-GCN"}

    body_rows = read_csv_rows(REQUIRED_FILES["phase2_bodypart"])
    body_subsets = {r["subset_name"] for r in body_rows}
    checks["bodypart_subsets_present"] = sorted(
        s for s in body_subsets if s in {"shared21_full", "upper_body", "upper_body_no_hands", "torso_arms", "no_head"}
    )

    goal_status = json.loads(REQUIRED_FILES["goal_status"].read_text(encoding="utf-8"))
    checks["goal_status_active"] = goal_status.get("goal_status") == "active"
    checks["goal_phase3_status"] = goal_status.get("phase_3", {}).get("status", "")

    stage3 = json.loads(REQUIRED_FILES["phase3_status"].read_text(encoding="utf-8"))
    checks["stage3_technical_validation"] = stage3.get("stage3_status") == "technical_validation_completed"

    readiness = json.loads(REQUIRED_FILES["phase3_readiness"].read_text(encoding="utf-8"))
    checks["readiness_keys"] = sorted(readiness.get("datasets", {}).keys())

    unified_rows = read_csv_rows(REQUIRED_FILES["unified_summary"])
    benchmarks = {r["benchmark"] for r in unified_rows}
    checks["unified_summary_benchmarks"] = sorted(benchmarks)
    checks["unified_summary_contains_pseudo_beat"] = "Pseudo-BEAT warm-start dry-run" in benchmarks

    return checks


def build_md(file_checks: Dict[str, Dict[str, object]], semantic_checks: Dict[str, object]) -> str:
    lines = ["# 姿态主线验证状态", ""]
    lines.append("## 文件存在性")
    lines.append("")
    for key, info in file_checks.items():
        status = "OK" if info["exists"] else "MISSING"
        lines.append(f"- `{key}`: `{status}`")
    lines.append("")
    lines.append("## 语义检查")
    lines.append("")
    for key, value in semantic_checks.items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    file_checks = verify_required_files()
    missing = [k for k, v in file_checks.items() if not v["exists"]]
    if missing:
        raise FileNotFoundError(f"Missing required pose artifacts: {missing}")
    semantic_checks = verify_semantics()
    status = {
        "files": file_checks,
        "semantic_checks": semantic_checks,
        "all_required_files_present": True,
    }
    json_path = OUT_DIR / "pose_pipeline_verification.json"
    md_path = OUT_DIR / "pose_pipeline_verification.md"
    json_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(build_md(file_checks, semantic_checks), encoding="utf-8")
    print(f"[DONE] json={json_path}")
    print(f"[DONE] md={md_path}")


if __name__ == "__main__":
    main()
