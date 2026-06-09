import json
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_ROOT = PROJECT_ROOT / "datasets"
OUT_DIR = PROJECT_ROOT / "experiments" / "pose" / "stage3_status"


def candidate_paths() -> Dict[str, List[Path]]:
    return {
        "BEAT": [
            DATASET_ROOT / "BEAT",
            DATASET_ROOT / "beat",
            DATASET_ROOT / "beat" / "raw",
            DATASET_ROOT / "beat_chinese",
            DATASET_ROOT / "BEAT_Dataset",
            DATASET_ROOT / "BEAT_Dataset" / "raw",
        ],
        "iMiGUE": [
            DATASET_ROOT / "iMiGUE",
            DATASET_ROOT / "imigue",
            DATASET_ROOT / "iMiGUE_dataset",
        ],
    }


def inspect_root(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {"exists": False}
    bvh_files = list(path.rglob("*.bvh"))
    npz_files = list(path.rglob("*.npz"))
    csv_files = list(path.rglob("*.csv"))
    return {
        "exists": True,
        "path": str(path),
        "bvh_count": len(bvh_files),
        "npz_count": len(npz_files),
        "csv_count": len(csv_files),
        "sample_bvh": [str(p) for p in bvh_files[:5]],
        "sample_csv": [str(p) for p in csv_files[:5]],
    }


def candidate_variants(path: Path) -> List[Path]:
    variants = [path]
    for rel in ("raw", "Raw", "data", "dataset", "Dataset", "bvh", "BVH"):
        variants.append(path / rel)
    return variants


def classify_ready(info: Dict[str, object]) -> str:
    if not info.get("exists"):
        return "missing"
    if int(info.get("bvh_count", 0)) > 0:
        return "raw_bvh_ready"
    if int(info.get("npz_count", 0)) > 0:
        return "processed_only"
    return "present_but_unusable"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    status: Dict[str, object] = {"datasets": {}}
    lines = ["# 外部迁移数据就绪检查", ""]

    for name, paths in candidate_paths().items():
        found = None
        for path in paths:
            for variant in candidate_variants(path):
                info = inspect_root(variant)
                if info.get("exists"):
                    found = info
                    if int(info.get("bvh_count", 0)) > 0 or int(info.get("npz_count", 0)) > 0:
                        break
            if found is not None and (int(found.get("bvh_count", 0)) > 0 or int(found.get("npz_count", 0)) > 0):
                break
        if found is None:
            found = {"exists": False}
        found["status"] = classify_ready(found)
        status["datasets"][name] = found

        lines.append(f"## {name}")
        lines.append(f"- status: `{found['status']}`")
        if found.get("exists"):
            lines.append(f"- path: `{found['path']}`")
            lines.append(f"- bvh_count: `{found.get('bvh_count', 0)}`")
            lines.append(f"- npz_count: `{found.get('npz_count', 0)}`")
            lines.append(f"- csv_count: `{found.get('csv_count', 0)}`")
        else:
            lines.append("- path: `not found under datasets/`")
        lines.append("")

    json_path = OUT_DIR / "external_transfer_readiness.json"
    md_path = OUT_DIR / "external_transfer_readiness.md"
    json_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[DONE] json={json_path}")
    print(f"[DONE] md={md_path}")


if __name__ == "__main__":
    main()
