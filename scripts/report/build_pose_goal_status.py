import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
POSE_ROOT = PROJECT_ROOT / "experiments" / "pose"
OUT_DIR = POSE_ROOT / "goal_status"

BASELINE_CSV = POSE_ROOT / "pose_baseline_summary.csv"
BACKBONE_CSV = POSE_ROOT / "pose_backbone_comparison_current.csv"
REPEATED_CSV = POSE_ROOT / "session5_repeated_seed_pilot" / "session5_repeated_seed_mean_std.csv"
BODYPART_CSV = POSE_ROOT / "bodypart_ablation_repeated_seed" / "session5_bodypart_repeated_seed_mean_std.csv"
STAGE3_STATUS_JSON = POSE_ROOT / "stage3_status" / "stage3_status.json"
READINESS_JSON = POSE_ROOT / "stage3_status" / "external_transfer_readiness.json"
VERIFICATION_JSON = POSE_ROOT / "verification" / "pose_pipeline_verification.json"
ARTIFACT_INDEX_MD = POSE_ROOT / "artifact_index" / "pose_artifact_index.md"
BUNDLE_STATUS_MD = POSE_ROOT / "bundle_status" / "rebuild_pose_bundle_status.md"


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    baseline = pd.read_csv(BASELINE_CSV)
    backbone = pd.read_csv(BACKBONE_CSV)
    repeated = pd.read_csv(REPEATED_CSV)
    bodypart = pd.read_csv(BODYPART_CSV)
    stage3 = load_json(STAGE3_STATUS_JSON)
    readiness = load_json(READINESS_JSON)
    verification = load_json(VERIFICATION_JSON)

    kin_best = baseline[(baseline["benchmark"] == "Kinematic Actors Emotions") & (baseline["model_name"] == "ST-GCN")].iloc[0]
    session5_base = baseline[(baseline["benchmark"] == "IEMOCAP Session5") & (baseline["model_name"] == "ST-GCN")].iloc[0]
    agcn_rep = repeated[repeated["model_name"] == "AGCN"].iloc[0]
    ctr_rep = repeated[repeated["model_name"] == "CTR-GCN"].iloc[0]
    torso = bodypart[bodypart["subset_name"] == "torso_arms"].iloc[0]
    upper_no_hands = bodypart[bodypart["subset_name"] == "upper_body_no_hands"].iloc[0]

    status = {
        "goal_status": "active",
        "phase_1": {
            "status": "completed",
            "evidence": str(BASELINE_CSV),
            "summary": {
                "kinematic_best_single_model": {
                    "model": "ST-GCN",
                    "acc": float(kin_best["acc"]),
                    "f1": float(kin_best["macro_f1"]),
                    "uar": float(kin_best["uar"]),
                },
                "session5_existing_best_single_model": {
                    "model": "ST-GCN",
                    "acc": float(session5_base["acc"]),
                    "f1": float(session5_base["macro_f1"]),
                    "uar": float(session5_base["uar"]),
                },
            },
        },
        "phase_2": {
            "status": "completed",
            "evidence": [str(BACKBONE_CSV), str(REPEATED_CSV), str(BODYPART_CSV)],
            "summary": {
                "session5_repeated_seed": {
                    "agcn": {
                        "acc_mean": float(agcn_rep["eval_acc_mean"]),
                        "acc_std": float(agcn_rep["eval_acc_std"]),
                        "f1_mean": float(agcn_rep["eval_macro_f1_mean"]),
                        "f1_std": float(agcn_rep["eval_macro_f1_std"]),
                        "uar_mean": float(agcn_rep["eval_uar_mean"]),
                        "uar_std": float(agcn_rep["eval_uar_std"]),
                    },
                    "ctrgcn": {
                        "acc_mean": float(ctr_rep["eval_acc_mean"]),
                        "acc_std": float(ctr_rep["eval_acc_std"]),
                        "f1_mean": float(ctr_rep["eval_macro_f1_mean"]),
                        "f1_std": float(ctr_rep["eval_macro_f1_std"]),
                        "uar_mean": float(ctr_rep["eval_uar_mean"]),
                        "uar_std": float(ctr_rep["eval_uar_std"]),
                    },
                    "current_recommendation": "AGCN",
                    "recommendation_reason": "Higher mean F1/UAR and better stability on Session5 repeated-seed.",
                },
                "bodypart": {
                    "torso_arms": {
                        "acc_mean": float(torso["val_acc_mean"]),
                        "uar_mean": float(torso["val_uar_mean"]),
                    },
                    "upper_body_no_hands": {
                        "acc_mean": float(upper_no_hands["val_acc_mean"]),
                        "uar_mean": float(upper_no_hands["val_uar_mean"]),
                    },
                    "current_signal": "Compact upper-body subsets outperform full shared21 on current Session5 dialogue line.",
                },
            },
        },
        "phase_3": {
            "status": stage3.get("stage3_status", "unknown"),
            "real_beat_completed": stage3.get("real_beat_completed", False),
            "external_readiness": readiness.get("datasets", {}),
            "summary": {
                "current_state": "technical validation completed; real transfer pending external raw data",
                "next_required_external_condition": "Real BEAT or iMiGUE raw data available under datasets/",
            },
        },
        "verification": {
            "status": "completed" if verification.get("all_required_files_present") else "incomplete",
            "evidence": str(VERIFICATION_JSON),
            "summary": verification.get("semantic_checks", {}),
        },
        "artifact_index": {
            "status": "completed" if ARTIFACT_INDEX_MD.exists() else "missing",
            "evidence": str(ARTIFACT_INDEX_MD),
        },
        "bundle_maintenance": {
            "status": "completed" if BUNDLE_STATUS_MD.exists() else "missing",
            "evidence": str(BUNDLE_STATUS_MD),
        },
        "overall_recommendation": {
            "research_mainline": "AGCN on Session5 with torso_arms / upper-body focused analysis retained as supporting evidence",
            "engineering_baseline": "ST-GCN",
            "external_transfer_priority": ["BEAT->AGCN", "BEAT->CTR-GCN", "iMiGUE as backup"],
        },
        "not_yet_done": [
            "Real BEAT shared21 conversion",
            "Real AGCN scratch vs warm-start",
            "Real CTR-GCN scratch vs warm-start",
        ],
    }

    json_path = OUT_DIR / "pose_goal_status.json"
    json_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    md = f"""# 姿态目标总状态

- 目标状态：`active`

## 阶段 1

- 状态：`completed`
- 证据：`{BASELINE_CSV}`
- `Kinematic` 当前最佳单模型：`ST-GCN`，ACC `{float(kin_best['acc']):.4f}` / F1 `{float(kin_best['macro_f1']):.4f}` / UAR `{float(kin_best['uar']):.4f}`
- `Session5` 现有最佳单模型基线：`ST-GCN`，ACC `{float(session5_base['acc']):.4f}` / F1 `{float(session5_base['macro_f1']):.4f}` / UAR `{float(session5_base['uar']):.4f}`

## 阶段 2

- 状态：`completed`
- `Session5 repeated-seed`
  - `AGCN`：ACC `{float(agcn_rep['eval_acc_mean']):.4f} ± {float(agcn_rep['eval_acc_std']):.4f}` / F1 `{float(agcn_rep['eval_macro_f1_mean']):.4f} ± {float(agcn_rep['eval_macro_f1_std']):.4f}` / UAR `{float(agcn_rep['eval_uar_mean']):.4f} ± {float(agcn_rep['eval_uar_std']):.4f}`
  - `CTR-GCN`：ACC `{float(ctr_rep['eval_acc_mean']):.4f} ± {float(ctr_rep['eval_acc_std']):.4f}` / F1 `{float(ctr_rep['eval_macro_f1_mean']):.4f} ± {float(ctr_rep['eval_macro_f1_std']):.4f}` / UAR `{float(ctr_rep['eval_uar_mean']):.4f} ± {float(ctr_rep['eval_uar_std']):.4f}`
  - 当前推荐：`AGCN`
- `body-part`
  - `torso_arms`：ACC `{float(torso['val_acc_mean']):.4f}` / UAR `{float(torso['val_uar_mean']):.4f}`
  - `upper_body_no_hands`：ACC `{float(upper_no_hands['val_acc_mean']):.4f}` / UAR `{float(upper_no_hands['val_uar_mean']):.4f}`

## 阶段 3

- 状态：`{stage3.get('stage3_status', 'unknown')}`
- 真实 `BEAT` 完成：`{stage3.get('real_beat_completed', False)}`
- `BEAT` readiness：`{readiness.get('datasets', {}).get('BEAT', {}).get('status', 'unknown')}`
- `iMiGUE` readiness：`{readiness.get('datasets', {}).get('iMiGUE', {}).get('status', 'unknown')}`
- 当前结论：阶段三技术验证已完成，正式迁移实验仍缺真实外部原始数据。

## 验证

- 状态：`{"completed" if verification.get("all_required_files_present") else "incomplete"}`
- 证据：`{VERIFICATION_JSON}`
- 当前验证覆盖：
  - 关键产物存在性
  - repeated-seed backbone 一致性
  - body-part 子集完整性
  - unified summary 是否纳入 `Pseudo-BEAT warm-start dry-run`

## 产物索引

- 状态：`{"completed" if ARTIFACT_INDEX_MD.exists() else "missing"}`
- 证据：`{ARTIFACT_INDEX_MD}`
- 作用：统一查看 docs / experiments / reports / scripts 中的关键姿态产物

## 一键维护

- 入口：`{PROJECT_ROOT / "scripts" / "rebuild_pose_bundle.py"}`
- 作用：统一重建阶段三状态、外部数据检查、总状态、产物索引、统一汇报和主线验证
- 最近一次运行状态：`{BUNDLE_STATUS_MD}`

## 总体建议

- 研究主线：`AGCN`
- 工程连续性基线：`ST-GCN`
- 外部迁移优先级：`BEAT->AGCN`，然后 `BEAT->CTR-GCN`

## 尚未完成

- 真实 `BEAT` shared21 转换
- 真实 `AGCN scratch vs warm-start`
- 真实 `CTR-GCN scratch vs warm-start`
"""
    md_path = OUT_DIR / "pose_goal_status.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"[DONE] json={json_path}")
    print(f"[DONE] md={md_path}")


if __name__ == "__main__":
    main()
