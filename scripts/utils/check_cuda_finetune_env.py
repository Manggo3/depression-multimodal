import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List


def hf_snapshot_status(model_id: str) -> Dict[str, str]:
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = cache_root / f"models--{model_id.replace('/', '--')}"
    refs_main = repo_dir / "refs" / "main"
    snapshots_dir = repo_dir / "snapshots"
    if not refs_main.exists() or not snapshots_dir.exists():
        return {"model_id": model_id, "status": "missing"}

    commit_hash = refs_main.read_text(encoding="utf-8").strip()
    if not commit_hash:
        return {"model_id": model_id, "status": "missing_ref"}

    snapshot_dir = snapshots_dir / commit_hash
    return {
        "model_id": model_id,
        "status": "ok" if snapshot_dir.exists() else "missing_snapshot",
        "snapshot_dir": str(snapshot_dir),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Check CUDA fine-tuning environment")
    parser.add_argument(
        "--model-id",
        action="append",
        default=[
            "superb/wav2vec2-base-superb-er",
            "mo-thecreator/vit-Facial-Expression-Recognition",
        ],
        help="HuggingFace model id to verify in local cache. Can be passed multiple times.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch

    package_status: Dict[str, bool] = {}
    for package_name in ["transformers", "torchaudio", "torchvision", "funasr"]:
        try:
            __import__(package_name)
            package_status[package_name] = True
        except Exception:
            package_status[package_name] = False

    payload: Dict[str, object] = {
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "cuda_devices": [],
        "packages": package_status,
        "hf_snapshots": [],
    }

    devices: List[Dict[str, object]] = []
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            devices.append(
                {
                    "index": idx,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
                    "capability": f"{props.major}.{props.minor}",
                }
            )
    payload["cuda_devices"] = devices
    payload["hf_snapshots"] = [hf_snapshot_status(model_id) for model_id in args.model_id]

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
