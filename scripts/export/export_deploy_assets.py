import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List


TEXT_DEFAULT_MODEL = "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"
AUDIO_DEFAULT_MODEL = "superb/wav2vec2-base-superb-er"
FACE_DEFAULT_MODEL = "src/face/fer_resnet18.onnx"
POSE_STACKING_DEFAULT = "experiments/pose/fusion/kinematic_actors_shared21_stacking_clean/stacking_model.pt"
POSE_STACKING_BILSTM_DEFAULT = "experiments/pose/fusion/kinematic_actors_shared21_stack_base_bilstm/best_model.pt"
POSE_STACKING_STGCN_DEFAULT = "experiments/pose/fusion/kinematic_actors_shared21_stack_base_stgcn/best_model.pt"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Missing required file: {src}")
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)


def write_json(path: Path, payload: Dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_existing_registry(path: Path) -> Dict:
    if not path.exists():
        return {"output_root": str(path.parent), "modalities": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"output_root": str(path.parent), "modalities": {}}


def save_hf_text_model(model_ref: str, out_dir: Path) -> Dict:
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as e:
        raise RuntimeError("transformers is required for text export: pip install transformers") from e

    tokenizer = AutoTokenizer.from_pretrained(model_ref)
    model = AutoModelForSequenceClassification.from_pretrained(model_ref)
    tokenizer.save_pretrained(out_dir)
    model.save_pretrained(out_dir)

    id2label = getattr(model.config, "id2label", {}) or {}
    return {
        "source": model_ref,
        "task": "text_sentiment",
        "max_length": 256,
        "id2label": {str(k): str(v) for k, v in id2label.items()},
    }


def save_hf_audio_model(model_ref: str, out_dir: Path) -> Dict:
    try:
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    except ImportError as e:
        raise RuntimeError("transformers is required for audio export: pip install transformers") from e

    feature_extractor = AutoFeatureExtractor.from_pretrained(model_ref)
    model = AutoModelForAudioClassification.from_pretrained(model_ref)
    feature_extractor.save_pretrained(out_dir)
    model.save_pretrained(out_dir)

    id2label = getattr(model.config, "id2label", {}) or {}
    return {
        "source": model_ref,
        "task": "speech_emotion_recognition",
        "sampling_rate": int(getattr(feature_extractor, "sampling_rate", 16000)),
        "id2label": {str(k): str(v) for k, v in id2label.items()},
    }


def export_text_assets(project_root: Path, out_root: Path, model_ref: str) -> Dict:
    text_dir = ensure_dir(out_root / "text")
    model_dir = ensure_dir(text_dir / "model")
    meta = save_hf_text_model(model_ref, model_dir)
    copy_file(project_root / "src/text/text.py", text_dir / "infer_text.py")
    write_json(text_dir / "labels.json", meta["id2label"])
    write_json(text_dir / "meta.json", meta)
    return {
        "asset_dir": str(text_dir),
        "model_dir": str(model_dir),
        "inference_script": str(text_dir / "infer_text.py"),
    }


def export_audio_assets(project_root: Path, out_root: Path, model_ref: str) -> Dict:
    audio_dir = ensure_dir(out_root / "audio")
    model_dir = ensure_dir(audio_dir / "model")
    meta = save_hf_audio_model(model_ref, model_dir)
    copy_file(project_root / "src/audio/audio.py", audio_dir / "infer_audio.py")
    write_json(audio_dir / "labels.json", meta["id2label"])
    write_json(audio_dir / "meta.json", meta)
    return {
        "asset_dir": str(audio_dir),
        "model_dir": str(model_dir),
        "inference_script": str(audio_dir / "infer_audio.py"),
    }


def export_face_assets(project_root: Path, out_root: Path, model_path: str) -> Dict:
    face_dir = ensure_dir(out_root / "face")
    src_model = (project_root / model_path).resolve() if not Path(model_path).is_absolute() else Path(model_path)
    copy_file(src_model, face_dir / "model.onnx")
    copy_file(project_root / "src/face/face.py", face_dir / "infer_face.py")
    labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    write_json(face_dir / "labels.json", {"labels": labels})
    write_json(
        face_dir / "meta.json",
        {
            "source_model": str(src_model),
            "task": "face_emotion_recognition",
            "input_size": [1, 1, 48, 48],
            "labels": labels,
        },
    )
    return {
        "asset_dir": str(face_dir),
        "model_path": str(face_dir / "model.onnx"),
        "inference_script": str(face_dir / "infer_face.py"),
    }


def export_pose_assets(
    project_root: Path,
    out_root: Path,
    stacking_ckpt: str,
    stacking_bilstm_ckpt: str,
    stacking_stgcn_ckpt: str,
) -> Dict:
    pose_dir = ensure_dir(out_root / "pose")
    deploy_dir = pose_dir

    stacking_src = (project_root / stacking_ckpt).resolve() if not Path(stacking_ckpt).is_absolute() else Path(stacking_ckpt)
    bilstm_src = (project_root / stacking_bilstm_ckpt).resolve() if not Path(stacking_bilstm_ckpt).is_absolute() else Path(stacking_bilstm_ckpt)
    stacking_stgcn_src = (project_root / stacking_stgcn_ckpt).resolve() if not Path(stacking_stgcn_ckpt).is_absolute() else Path(stacking_stgcn_ckpt)
    bilstm_ckpt = torch_load_checkpoint(bilstm_src)
    stgcn_ckpt = torch_load_checkpoint(stacking_stgcn_src)
    stacking_ckpt_obj = torch_load_checkpoint(stacking_src)
    fusion_payload = {
        "kind": "pose_fusion",
        "labels": {
            "label2id": bilstm_ckpt["label2id"],
        },
        "bilstm": bilstm_ckpt,
        "stgcn": stgcn_ckpt,
        "stacking": stacking_ckpt_obj,
    }
    save_torch_checkpoint(fusion_payload, deploy_dir / "fusion_model.pt")
    copy_file(project_root / "deploy_models/pose/infer_pose.py", deploy_dir / "infer_pose.py")
    write_json(
        deploy_dir / "meta.json",
        {
            "task": "skeleton_emotion_recognition",
            "deploy_choice": "shared21_bilstm_stgcn_stacking_fusion",
            "joint_layout": "shared21",
            "checkpoint": str(deploy_dir / "fusion_model.pt"),
            "runtime": "pytorch",
        },
    )

    return {
        "asset_dir": str(pose_dir),
        "inference_script": str(deploy_dir / "infer_pose.py"),
        "model_path": str(deploy_dir / "fusion_model.pt"),
    }


def torch_load_checkpoint(path: Path) -> Dict:
    try:
        import torch
    except ImportError as e:
        raise RuntimeError("torch is required for pose export: pip install torch") from e
    return torch.load(path, map_location="cpu")


def save_torch_checkpoint(payload: Dict, path: Path) -> None:
    try:
        import torch
    except ImportError as e:
        raise RuntimeError("torch is required for pose export: pip install torch") from e
    ensure_dir(path.parent)
    torch.save(payload, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Export four-modality deploy assets into one portable directory")
    parser.add_argument("--out-dir", type=str, default="deploy_models")
    parser.add_argument("--text-model", type=str, default=TEXT_DEFAULT_MODEL)
    parser.add_argument("--audio-model", type=str, default=AUDIO_DEFAULT_MODEL)
    parser.add_argument("--face-model-path", type=str, default=FACE_DEFAULT_MODEL)
    parser.add_argument("--pose-stacking-ckpt", type=str, default=POSE_STACKING_DEFAULT)
    parser.add_argument("--pose-stacking-bilstm-ckpt", type=str, default=POSE_STACKING_BILSTM_DEFAULT)
    parser.add_argument("--pose-stacking-stgcn-ckpt", type=str, default=POSE_STACKING_STGCN_DEFAULT)
    parser.add_argument(
        "--skip",
        nargs="*",
        default=[],
        choices=["text", "audio", "face", "pose"],
        help="Optional modalities to skip",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    out_root = ensure_dir(Path(args.out_dir).expanduser().resolve())
    registry_path = out_root / "model_registry.json"
    registry: Dict[str, Dict] = load_existing_registry(registry_path)
    registry["output_root"] = str(out_root)
    registry.setdefault("modalities", {})
    completed: List[str] = []

    if "text" not in args.skip:
        registry["modalities"]["text"] = export_text_assets(project_root, out_root, args.text_model)
        completed.append("text")
    if "audio" not in args.skip:
        registry["modalities"]["audio"] = export_audio_assets(project_root, out_root, args.audio_model)
        completed.append("audio")
    if "face" not in args.skip:
        registry["modalities"]["face"] = export_face_assets(project_root, out_root, args.face_model_path)
        completed.append("face")
    if "pose" not in args.skip:
        registry["modalities"]["pose"] = export_pose_assets(
            project_root,
            out_root,
            args.pose_stacking_ckpt,
            args.pose_stacking_bilstm_ckpt,
            args.pose_stacking_stgcn_ckpt,
        )
        completed.append("pose")

    write_json(registry_path, registry)
    print(f"[DONE] exported modalities: {', '.join(completed)}")
    print(f"[DONE] output_dir={out_root}")


if __name__ == "__main__":
    main()
