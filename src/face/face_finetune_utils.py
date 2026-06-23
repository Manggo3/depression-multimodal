import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def resolve_hf_snapshot_dir(model_id: str) -> Optional[Path]:
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = cache_root / f"models--{model_id.replace('/', '--')}"
    refs_main = repo_dir / "refs" / "main"
    snapshots_dir = repo_dir / "snapshots"
    if not refs_main.exists() or not snapshots_dir.exists():
        return None
    commit_hash = refs_main.read_text(encoding="utf-8").strip()
    if not commit_hash:
        return None
    snapshot_dir = snapshots_dir / commit_hash
    return snapshot_dir if snapshot_dir.exists() else None


def read_face_rows(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_path = (row.get("image_path") or row.get("face_path") or "").strip()
            label = (
                row.get("label_eval4")
                or row.get("label_eval")
                or row.get("label")
                or row.get("label_raw7")
                or ""
            ).strip()
            if not image_path or not label:
                continue
            img = Path(image_path)
            if not img.is_absolute():
                img = (path.parent / img).resolve()
            rows.append(
                {
                    "utt_id": (row.get("utt_id") or img.stem).strip(),
                    "image_path": str(img),
                    "label": label,
                    "split": (row.get("split") or "").strip(),
                    "dataset_name": (row.get("dataset_name") or "").strip(),
                }
            )
    return rows


def build_label_vocab(rows: List[Dict[str, str]]) -> Dict[str, int]:
    labels = sorted({row["label"] for row in rows})
    return {label: idx for idx, label in enumerate(labels)}


def encode_rows(rows: List[Dict[str, str]], label2id: Dict[str, int]) -> List[Dict[str, object]]:
    return [{**row, "label_id": int(label2id[row["label"]])} for row in rows]


def load_face_detector():
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Failed to load Haar face detector from {cascade_path}")
    return detector


def detect_primary_face(frame: np.ndarray, detector) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: int(f[2] * f[3]))
    return frame[y : y + h, x : x + w]


def center_crop_square(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    size = min(h, w)
    y1 = (h - size) // 2
    x1 = (w - size) // 2
    return frame[y1 : y1 + size, x1 : x1 + size]


def load_image_rgb(image_path: str, detector=None) -> np.ndarray:
    frame = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"Failed to decode image: {image_path}")

    if frame.shape[0] <= 64 and frame.shape[1] <= 64:
        roi = frame
    else:
        roi = detect_primary_face(frame, detector) if detector is not None else None
        if roi is None or roi.size == 0:
            roi = center_crop_square(frame)

    return cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
