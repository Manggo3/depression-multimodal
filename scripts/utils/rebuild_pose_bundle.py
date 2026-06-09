import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PYTHON = sys.executable

STEPS = [
    ("report", "build_pose_stage3_status.py"),
    ("utils", "check_pose_external_transfer_readiness.py"),
    ("data", "build_pose_artifact_index.py"),
    ("report", "build_pose_unified_report.py"),
    ("utils", "verify_pose_pipeline_status.py"),
    ("report", "build_pose_goal_status.py"),
]


def run_step(step: tuple) -> dict:
    subdir, script_name = step
    script_path = PROJECT_ROOT / "scripts" / subdir / script_name
    cmd = [PYTHON, str(script_path)]
    print(f"[RUN] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    return {
        "script": script_name,
        "path": str(script_path),
        "ran_at": datetime.now().isoformat(timespec="seconds"),
    }


def main() -> None:
    runs = []
    for step in STEPS:
        runs.append(run_step(step))
    out_dir = PROJECT_ROOT / "experiments" / "pose" / "bundle_status"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "success",
        "python": PYTHON,
        "ran_at": datetime.now().isoformat(timespec="seconds"),
        "steps": runs,
    }
    json_path = out_dir / "rebuild_pose_bundle_status.json"
    md_path = out_dir / "rebuild_pose_bundle_status.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_lines = [
        "# Pose Bundle Rebuild Status",
        "",
        f"- status: `{payload['status']}`",
        f"- python: `{payload['python']}`",
        f"- ran_at: `{payload['ran_at']}`",
        "",
        "## Steps",
        "",
    ]
    for item in runs:
        md_lines.append(f"- `{item['script']}` at `{item['ran_at']}`")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[DONE] bundle_json={json_path}")
    print(f"[DONE] bundle_md={md_path}")
    print("[DONE] Pose bundle rebuilt successfully.")


if __name__ == "__main__":
    main()
