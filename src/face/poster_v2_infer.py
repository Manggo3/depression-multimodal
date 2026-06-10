"""POSTER V2 inference wrapper for face emotion recognition.

Usage:
    from src.face.poster_v2_infer import POSTERv2Recognizer
    rec = POSTERv2Recognizer('external/POSTER_V2')
    label, conf, probs = rec.predict(image_bgr)
"""
import sys
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


EMOTION_LABELS_7 = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def _patch_torch_load():
    """Patch torch.load defaults for CPU compatibility."""
    import __main__
    # Define recorder classes needed for checkpoint unpickling
    for cls_name in ("RecorderMeter", "RecorderMeter1"):
        if not hasattr(__main__, cls_name):
            setattr(__main__, cls_name, type(cls_name, (), {}))

    _original = torch.load

    def _patched(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        kwargs.setdefault("map_location", torch.device("cpu"))
        return _original(*args, **kwargs)

    torch.load = _patched


class POSTERv2Recognizer:
    """POSTER V2 face emotion recognition model."""

    def __init__(
        self,
        project_root: str,
        checkpoint_name: str = "rafdb_best.pth",
        device: str = "cpu",
        num_classes: int = 7,
    ):
        _patch_torch_load()

        self.project_root = Path(project_root)
        self.device = torch.device(device)
        self.num_classes = num_classes

        # Add project root to sys.path for relative imports
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))

        # Import model
        from models.PosterV2_7cls import pyramid_trans_expr2

        # Create model
        self.model = pyramid_trans_expr2(img_size=224, num_classes=num_classes)

        # Load checkpoint
        ckpt_path = self.project_root / "checkpoint" / checkpoint_name
        checkpoint = torch.load(str(ckpt_path))
        state_dict = checkpoint.get("state_dict", checkpoint)

        # Handle DataParallel keys
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("module."):
                k = k[7:]
            new_state_dict[k] = v

        self.model.load_state_dict(new_state_dict, strict=False)
        self.model.to(self.device)
        self.model.eval()

        # Preprocessing
        self.transform = _build_transform()

        # Label mapping
        self.labels = EMOTION_LABELS_7

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """Predict emotion from a BGR image.

        Returns: (label, confidence, {label: probability})
        """
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        idx = int(np.argmax(probs))
        label = self.labels[idx]
        conf = float(probs[idx])
        prob_dict = {l: float(p) for l, p in zip(self.labels, probs)}
        return label, conf, prob_dict

    def predict_from_path(self, image_path: str) -> Tuple[str, float, Dict[str, float]]:
        """Predict emotion from an image file path."""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
        return self.predict(img)


def _build_transform():
    """Build the standard POSTER V2 preprocessing transform."""
    from torchvision import transforms
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
