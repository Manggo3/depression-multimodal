# -*- coding: utf-8 -*-
"""评测新的 Face 模型

评测 dima806/facial_emotions_image_detection 在 FER2013 和 EmotionTalk 上的表现。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def read_face_rows_from_csv(csv_path: Path) -> List[Dict[str, str]]:
    """读取面部 CSV 文件"""
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def resolve_hf_snapshot_dir(model_id: str) -> Optional[Path]:
    """Resolve a locally cached Hugging Face snapshot directory."""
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


def build_transformers_pipeline(model_id: str):
    """Load a transformers image pipeline."""
    from transformers import pipeline

    local_snapshot = resolve_hf_snapshot_dir(model_id)
    if local_snapshot is not None:
        print(f"Using local snapshot: {local_snapshot}")
        return pipeline("image-classification", model=str(local_snapshot))

    print(f"Downloading model: {model_id}")
    return pipeline("image-classification", model=model_id)


def load_face_detector():
    """Load an ASCII-path-safe OpenCV face detector."""
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if cascade_path.exists():
        detector = cv2.CascadeClassifier(str(cascade_path))
        if not detector.empty():
            return ("haar", detector)
    return None


def detect_primary_face_haar(frame: np.ndarray, detector) -> Optional[np.ndarray]:
    """Return the best face crop from a BGR frame using Haar cascade."""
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
    return frame[y:y + h, x:x + w]


def detect_primary_face_bgr(frame: np.ndarray, detector) -> Optional[np.ndarray]:
    """Return the best face crop from a BGR frame."""
    if detector is None:
        return None
    kind, model = detector
    if kind == "haar":
        return detect_primary_face_haar(frame, model)
    return None


def center_crop_square(frame: np.ndarray) -> np.ndarray:
    """Fallback crop when face detection fails."""
    h, w = frame.shape[:2]
    size = min(h, w)
    y1 = (h - size) // 2
    x1 = (w - size) // 2
    return frame[y1:y1 + size, x1:x1 + size]


def normalize_pred_label(pred_label_raw: str, id2label: Dict[int, str]) -> str:
    """Map raw pipeline label to normalized emotion name."""
    raw = str(pred_label_raw).strip()
    if raw.upper().startswith("LABEL_"):
        try:
            idx = int(raw.split("_")[-1])
            raw = str(id2label.get(idx, id2label.get(str(idx), raw)))
        except ValueError:
            pass
    raw = raw.lower().strip()
    fallback_label_map = {
        "label_0": "angry",
        "label_1": "disgust",
        "label_2": "fear",
        "label_3": "happy",
        "label_4": "neutral",
        "label_5": "sad",
        "label_6": "surprise",
    }
    if raw in fallback_label_map:
        raw = fallback_label_map[raw]
    labels_map = {
        "angry": "angry",
        "anger": "angry",
        "disgust": "disgust",
        "fear": "fear",
        "fearful": "fear",
        "happy": "happy",
        "happiness": "happy",
        "joy": "happy",
        "sad": "sad",
        "sadness": "sad",
        "surprise": "surprise",
        "surprised": "surprise",
        "neutral": "neutral",
    }
    return labels_map.get(raw, raw)


def compute_per_class_metrics(y_true: List[str], y_pred: List[str]) -> Dict:
    """计算分类别指标"""
    from collections import Counter

    labels = sorted(set(y_true) | set(y_pred))
    results = {}

    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        support = sum(1 for t in y_true if t == label)

        results[label] = {
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1': round(f1, 4),
            'support': support,
            'tp': tp,
            'fp': fp,
            'fn': fn,
        }

    # Overall metrics
    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / total if total > 0 else 0

    f1_values = [r['f1'] for r in results.values()]
    recall_values = [r['recall'] for r in results.values()]
    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0
    uar = sum(recall_values) / len(recall_values) if recall_values else 0

    return {
        'overall': {
            'accuracy': round(accuracy, 4),
            'macro_f1': round(macro_f1, 4),
            'uar': round(uar, 4),
            'total_samples': total,
            'correct_samples': correct,
        },
        'per_class': results,
    }


def benchmark_face_model(
    manifest_csv: str,
    output_dir: str,
    model_id: str,
    model_name: str,
):
    """评测 Face 模型"""
    manifest_path = Path(manifest_csv)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 读取数据集
    rows = read_face_rows_from_csv(manifest_path)
    print(f"Loaded {len(rows)} samples from {manifest_path.name}")

    # 获取数据集名称
    dataset_name = manifest_path.stem.replace("face_", "").replace("_test", "").replace("_train", "").replace("_val", "").replace("_1f", "")

    # 加载模型
    print(f"\nLoading model: {model_id}")
    pipe = build_transformers_pipeline(model_id)
    detector = load_face_detector()
    id2label = getattr(getattr(pipe, "model", None), "config", None)
    id2label_map = getattr(id2label, "id2label", {}) if id2label is not None else {}

    # 评测
    print(f"\nEvaluating {model_name}...")
    y_true = []
    y_pred = []

    for idx, row in enumerate(rows):
        label_eval = row.get("label_eval4") or row.get("label_eval") or row.get("label") or ""
        image_path = row.get("image_path") or row.get("face_path") or ""

        if not label_eval or not image_path:
            continue

        try:
            # 使用 numpy 读取中文路径
            frame = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue

            # FER2013 已经是对齐的人脸；EmotionTalk 等全帧图像需要先做人脸检测。
            if frame.shape[0] <= 64 and frame.shape[1] <= 64:
                roi = frame
            else:
                roi = detect_primary_face_bgr(frame, detector)
                if roi is None or roi.size == 0:
                    roi = center_crop_square(frame)

            # 转换为 PIL Image
            from PIL import Image
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            # 推理
            result = pipe(pil_img)
            if isinstance(result, list) and result:
                pred_label_raw = result[0].get("label", "unknown")
                pred_label = normalize_pred_label(pred_label_raw, id2label_map)
            else:
                continue

            y_true.append(label_eval)
            y_pred.append(pred_label)

        except Exception as e:
            if len(y_true) < 3:
                print(f"Error processing {image_path}: {e}")
            continue

        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx + 1}/{len(rows)} samples")

    print(f"  Total processed: {len(y_true)} samples")

    # 计算指标
    results = compute_per_class_metrics(y_true, y_pred)

    # 保存结果
    output_file = output_path / f"{model_name}_{dataset_name}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 打印结果
    print(f"\n=== {model_name} on {dataset_name} ===")
    print(f"Accuracy: {results['overall']['accuracy']:.4f}")
    print(f"Macro F1: {results['overall']['macro_f1']:.4f}")
    print(f"UAR: {results['overall']['uar']:.4f}")

    print(f"\nPer-class results:")
    for label, metrics in sorted(results['per_class'].items()):
        print(f"  {label}: P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, F1={metrics['f1']:.4f}, Support={metrics['support']}")

    print(f"\nResults saved to: {output_file}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Benchmark New Face Models")
    parser.add_argument("--manifest-csv", type=str, required=True, help="Path to manifest CSV")
    parser.add_argument("--output-dir", type=str, default="experiments/per_class/face_new_models", help="Output directory")
    parser.add_argument("--model-id", type=str, default="dima806/facial_emotions_image_detection", help="HuggingFace model ID")
    parser.add_argument("--model-name", type=str, default="dima806_vit", help="Model name for output")
    args = parser.parse_args()

    benchmark_face_model(
        manifest_csv=args.manifest_csv,
        output_dir=args.output_dir,
        model_id=args.model_id,
        model_name=args.model_name,
    )
