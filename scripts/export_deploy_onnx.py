import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    AutoModelForSequenceClassification,
)


class TextOnnxWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


class AudioOnnxWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        return self.model(input_values=input_values).logits


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def dynamic_axes(names_in, names_out):
    axes = {}
    for name in names_in:
        if name in {"input_ids", "attention_mask"}:
            axes[name] = {0: "batch", 1: "seq"}
        elif name == "input_values":
            axes[name] = {0: "batch", 1: "audio_len"}
        elif name == "sequence":
            axes[name] = {0: "batch", 1: "time"}
    for name in names_out:
        axes[name] = {0: "batch"}
    return axes


def export_text_onnx(text_dir: Path) -> Path:
    model_dir = text_dir / "model"
    onnx_path = text_dir / "model.onnx"
    model = TextOnnxWrapper(AutoModelForSequenceClassification.from_pretrained(str(model_dir)))
    model.eval()

    input_ids = torch.ones((1, 16), dtype=torch.long)
    attention_mask = torch.ones((1, 16), dtype=torch.long)

    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        str(onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes(["input_ids", "attention_mask"], ["logits"]),
        opset_version=17,
    )
    return onnx_path


def export_audio_onnx(audio_dir: Path) -> Path:
    model_dir = audio_dir / "model"
    onnx_path = audio_dir / "model.onnx"
    model = AudioOnnxWrapper(AutoModelForAudioClassification.from_pretrained(str(model_dir)))
    model.eval()
    feature_extractor = AutoFeatureExtractor.from_pretrained(str(model_dir))
    sample_rate = int(getattr(feature_extractor, "sampling_rate", 16000))
    input_values = torch.zeros((1, sample_rate * 2), dtype=torch.float32)

    torch.onnx.export(
        model,
        (input_values,),
        str(onnx_path),
        input_names=["input_values"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes(["input_values"], ["logits"]),
        opset_version=17,
    )
    return onnx_path


def import_pose_module(pose_script: Path):
    spec = importlib.util.spec_from_file_location("deploy_pose_module", str(pose_script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import pose module from {pose_script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_pose_module"] = module
    spec.loader.exec_module(module)
    return module


class FusionOnnxWrapper(nn.Module):
    def __init__(self, pose_mod, checkpoint_path: Path):
        super().__init__()
        model, _, fusion_ckpt = pose_mod.load_fusion_model(checkpoint_path, "cpu")
        self.model = model
        self.feature_mode = str(fusion_ckpt["bilstm"].get("feature_mode", "joint"))
        self.bilstm_seq_len = int(fusion_ckpt["bilstm"]["seq_len"])
        self.stgcn_seq_len = int(fusion_ckpt["stgcn"]["seq_len"])
        self.num_joints = int(fusion_ckpt["stgcn"]["num_joints"])

    def _normalize_pose(self, seq: torch.Tensor) -> torch.Tensor:
        xyz = seq[..., :3]
        vis = seq[..., 3:4]
        if seq.shape[2] > 24:
            root = (xyz[:, :, 23:24, :] + xyz[:, :, 24:25, :]) * 0.5
        else:
            root = xyz[:, :, 0:1, :]
        xyz = xyz - root
        scale = torch.linalg.norm(xyz, dim=3).mean(dim=2, keepdim=True).clamp(min=1e-4).unsqueeze(-1)
        xyz = xyz / scale
        return torch.cat([xyz, vis], dim=3)

    def _temporal_resize(self, seq: torch.Tensor, target_len: int) -> torch.Tensor:
        if seq.shape[1] == target_len:
            return seq
        n, t, v, c = seq.shape
        x = seq.permute(0, 2, 3, 1).reshape(n, v * c, t)
        x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        return x.reshape(n, v, c, target_len).permute(0, 3, 1, 2)

    def _build_features(self, seq: torch.Tensor) -> torch.Tensor:
        if self.feature_mode == "joint":
            return seq
        vel = torch.zeros_like(seq)
        if seq.shape[1] > 1:
            vel[:, 1:] = seq[:, 1:] - seq[:, :-1]
        if self.feature_mode == "velocity":
            return vel
        if self.feature_mode == "joint+velocity":
            return torch.cat([seq, vel], dim=3)
        raise ValueError(f"Unknown feature_mode: {self.feature_mode}")

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        norm = self._normalize_pose(sequence)

        bilstm_seq = self._temporal_resize(norm, self.bilstm_seq_len)
        bilstm_feat = self._build_features(bilstm_seq)
        bilstm_x = bilstm_feat.reshape(bilstm_feat.shape[0], bilstm_feat.shape[1], -1)

        stgcn_seq = self._temporal_resize(norm, self.stgcn_seq_len)
        stgcn_x = stgcn_seq.permute(0, 3, 1, 2)

        return torch.softmax(self.model(bilstm_x, stgcn_x), dim=1)


def export_pose_onnx(pose_dir: Path) -> Path:
    pose_script = pose_dir / "infer_pose.py"
    checkpoint_path = pose_dir / "fusion_model.pt"
    onnx_path = pose_dir / "model.onnx"
    pose_mod = import_pose_module(pose_script)
    wrapper = FusionOnnxWrapper(pose_mod, checkpoint_path)
    wrapper.eval()

    dummy_t = max(wrapper.bilstm_seq_len, wrapper.stgcn_seq_len)
    dummy = torch.zeros((1, dummy_t, wrapper.num_joints, 4), dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(onnx_path),
        input_names=["sequence"],
        output_names=["probs"],
        dynamic_axes=dynamic_axes(["sequence"], ["probs"]),
        opset_version=17,
    )
    return onnx_path


def update_meta(meta_path: Path, onnx_path: Path) -> None:
    meta = load_json(meta_path) if meta_path.exists() else {}
    meta["onnx_path"] = str(onnx_path)
    write_json(meta_path, meta)


def update_registry(registry_path: Path, modality: str, onnx_path: Path) -> None:
    if not registry_path.exists():
        return
    payload = load_json(registry_path)
    payload.setdefault("modalities", {}).setdefault(modality, {})
    payload["modalities"][modality]["onnx_path"] = str(onnx_path)
    write_json(registry_path, payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Export deploy_models to ONNX while keeping original models untouched")
    parser.add_argument("--deploy-root", type=str, default="deploy_models")
    parser.add_argument(
        "--modalities",
        nargs="*",
        default=["text", "audio", "pose"],
        choices=["text", "audio", "pose"],
    )
    return parser.parse_args()


def main() -> None:
    try:
        import onnx  # noqa: F401
    except ImportError as e:
        raise RuntimeError("onnx is required before export. Install it in yyz_env first.") from e

    args = parse_args()
    root = Path(args.deploy_root).expanduser().resolve()
    registry_path = root / "model_registry.json"
    exported = []

    if "text" in args.modalities:
        onnx_path = export_text_onnx(root / "text")
        update_meta(root / "text" / "meta.json", onnx_path)
        update_registry(registry_path, "text", onnx_path)
        exported.append(f"text={onnx_path}")

    if "audio" in args.modalities:
        onnx_path = export_audio_onnx(root / "audio")
        update_meta(root / "audio" / "meta.json", onnx_path)
        update_registry(registry_path, "audio", onnx_path)
        exported.append(f"audio={onnx_path}")

    if "pose" in args.modalities:
        onnx_path = export_pose_onnx(root / "pose")
        update_meta(root / "pose" / "meta.json", onnx_path)
        update_registry(registry_path, "pose", onnx_path)
        exported.append(f"pose={onnx_path}")

    print("[DONE] exported ONNX:")
    for item in exported:
        print(item)


if __name__ == "__main__":
    main()
