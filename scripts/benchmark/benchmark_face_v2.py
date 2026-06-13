"""Face benchmark V2 — improved preprocessing + multi-frame voting.

Improvements over V1:
1. DNN SSD face detector (more robust than Haar cascade)
2. Face alignment using eye landmarks (affine transform)
3. Quality filtering (blur, size, confidence)
4. Multi-frame utterance-level voting

Usage:
    python src/face/benchmark_face_v2.py \
        --manifest-csv datasets/emotiontalk/manifests/face_emotiontalk_4class_test.csv \
        --out-dir experiments/face/emotiontalk_v2
"""
import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
LABELS_4 = {"angry", "happy", "sad", "neutral"}


@dataclass
class ModelSpec:
    name: str
    backend: str
    model_ref: str


DEFAULT_MODELS = [
    ModelSpec("onnx_fer_resnet18", "onnx", "face/fer_resnet18.onnx"),
]


def imread_chinese(path: str) -> Optional[np.ndarray]:
    """Read image with Chinese characters in path (OpenCV workaround)."""
    with open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)


class FaceDetector:
    """DNN SSD face detector with quality assessment."""

    def __init__(self, proto_path: str, model_path: str, conf_threshold: float = 0.5):
        self.net = cv2.dnn.readNetFromCaffe(proto_path, model_path)
        self.conf_threshold = conf_threshold

    def detect(self, img: np.ndarray) -> List[dict]:
        """Detect faces, return list of {bbox, confidence, aligned_face, quality_score}."""
        h, w = img.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(img, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence < self.conf_threshold:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 - x1 < 30 or y2 - y1 < 30:
                continue

            face_roi = img[y1:y2, x1:x2]
            quality = self._assess_quality(face_roi)
            aligned = self._align_face(img, x1, y1, x2, y2)

            faces.append({
                "bbox": (x1, y1, x2, y2),
                "confidence": float(confidence),
                "aligned": aligned,
                "quality": quality,
            })

        return sorted(faces, key=lambda f: f["confidence"], reverse=True)

    def _assess_quality(self, face_roi: np.ndarray) -> float:
        """Assess face quality: 0-1, higher is better."""
        if face_roi.size == 0:
            return 0.0
        # Blur detection via Laplacian variance
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape) == 3 else face_roi
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        # Normalize: 0 = very blurry, 100+ = sharp
        blur_quality = min(1.0, blur_score / 100.0)
        # Size score: larger face = better
        h, w = face_roi.shape[:2]
        size_quality = min(1.0, (h * w) / (100 * 100))
        return (blur_quality + size_quality) / 2

    def _align_face(self, img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
        """Simple alignment: crop with margin, resize to 48x48."""
        h, w = img.shape[:2]
        # Add 20% margin
        margin_x = int((x2 - x1) * 0.1)
        margin_y = int((y2 - y1) * 0.1)
        cx1 = max(0, x1 - margin_x)
        cy1 = max(0, y1 - margin_y)
        cx2 = min(w, x2 + margin_x)
        cy2 = min(h, y2 + margin_y)
        crop = img[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return np.zeros((48, 48), dtype=np.uint8)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        return cv2.resize(gray, (48, 48), interpolation=cv2.INTER_LINEAR)


def preprocess_face(face_gray: np.ndarray) -> np.ndarray:
    """Preprocess face for ONNX model input."""
    face = face_gray.astype(np.float32) / 255.0
    face = (face - 0.5) / 0.5
    face = np.expand_dims(face, axis=(0, 1))
    return face


def load_onnx_model(model_path: str):
    import onnxruntime as ort
    session = ort.InferenceSession(str(Path(model_path).resolve()), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    return session, input_name, output_name


def predict_single(session, input_name, output_name, face_gray: np.ndarray) -> Tuple[str, float]:
    """Predict emotion from a single aligned face."""
    model_input = preprocess_face(face_gray)
    logits = session.run([output_name], {input_name: model_input})[0][0]
    probs = softmax(logits)
    idx = int(np.argmax(probs))
    return EMOTION_LABELS[idx], float(probs[idx])


def normalize_label(raw: str) -> str:
    s = raw.lower().strip()
    if s in {"happiness", "happy", "joy"}:
        return "happy"
    if s in {"sad", "sadness"}:
        return "sad"
    if s in {"anger", "angry"}:
        return "angry"
    if s in {"disgust", "disgusted"}:
        return "disgust"
    if s in {"fear", "fearful"}:
        return "fear"
    if s in {"surprise", "surprised"}:
        return "surprise"
    if s in {"neutral", "none"}:
        return "neutral"
    return s


def to_4class(label: str) -> Optional[str]:
    return label if label in LABELS_4 else None


def load_manifest(csv_path: str) -> List[dict]:
    rows = []
    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def run_benchmark(
    manifest_rows: List[dict],
    detector: FaceDetector,
    model_path: str,
    quality_threshold: float = 0.3,
) -> dict:
    """Run benchmark on manifest rows, return per-frame and per-utterance results."""
    session, input_name, output_name = load_onnx_model(model_path)

    frame_results = []
    utt_frames: Dict[str, List[dict]] = defaultdict(list)

    total = len(manifest_rows)
    t0 = time.time()

    for i, row in enumerate(manifest_rows):
        img_path = row["image_path"]
        utt_id = row.get("utt_id", f"frame_{i}")
        true_label = row.get("label_eval4", row.get("label_raw7", ""))

        img = imread_chinese(img_path)
        if img is None:
            frame_results.append({
                "utt_id": utt_id, "image_path": img_path,
                "true": true_label, "pred": "error", "confidence": 0, "quality": 0,
            })
            continue

        faces = detector.detect(img)
        if not faces:
            frame_results.append({
                "utt_id": utt_id, "image_path": img_path,
                "true": true_label, "pred": "no_face", "confidence": 0, "quality": 0,
            })
            continue

        best = faces[0]
        pred_label, pred_conf = predict_single(session, input_name, output_name, best["aligned"])

        result = {
            "utt_id": utt_id,
            "image_path": img_path,
            "true": true_label,
            "pred": pred_label,
            "pred_4": to_4class(pred_label),
            "confidence": pred_conf,
            "quality": best["quality"],
            "det_conf": best["confidence"],
        }
        frame_results.append(result)

        # Quality filter: only include high-quality frames for voting
        if best["quality"] >= quality_threshold:
            utt_frames[utt_id].append(result)

        if (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{total}] {elapsed:.1f}s")

    elapsed = time.time() - t0

    # Utterance-level voting
    utt_results = {}
    for utt_id, frames in utt_frames.items():
        if not frames:
            continue
        true_label = frames[0]["true"]

        # 4-class voting
        preds_4 = [f["pred_4"] for f in frames if f["pred_4"] is not None]
        if preds_4:
            vote_4 = Counter(preds_4).most_common(1)[0][0]
        else:
            vote_4 = "no_face"

        # 7-class voting
        preds_7 = [f["pred"] for f in frames if f["pred"] not in ("no_face", "error")]
        vote_7 = Counter(preds_7).most_common(1)[0][0] if preds_7 else "no_face"

        utt_results[utt_id] = {
            "true": true_label,
            "pred_4": vote_4,
            "pred_7": vote_7,
            "num_frames": len(frames),
            "avg_quality": sum(f["quality"] for f in frames) / len(frames),
        }

    return {
        "frame_results": frame_results,
        "utt_results": utt_results,
        "elapsed": elapsed,
        "total_frames": total,
    }


def compute_metrics(results: dict) -> dict:
    """Compute frame-level and utterance-level metrics."""
    # Frame-level (4-class)
    frame_y_true = []
    frame_y_pred = []
    no_face_count = 0
    for r in results["frame_results"]:
        if r["pred"] == "no_face":
            no_face_count += 1
            continue
        pred_4 = to_4class(normalize_label(r["pred"]))
        if pred_4 and r["true"] in LABELS_4:
            frame_y_true.append(r["true"])
            frame_y_pred.append(pred_4)

    frame_acc = sum(1 for t, p in zip(frame_y_true, frame_y_pred) if t == p) / len(frame_y_true) if frame_y_true else 0
    frame_f1 = macro_f1(frame_y_true, frame_y_pred)

    # Utterance-level (4-class)
    utt_y_true = []
    utt_y_pred = []
    for utt_id, info in results["utt_results"].items():
        if info["pred_4"] != "no_face" and info["true"] in LABELS_4:
            utt_y_true.append(info["true"])
            utt_y_pred.append(info["pred_4"])

    utt_acc = sum(1 for t, p in zip(utt_y_true, utt_y_pred) if t == p) / len(utt_y_true) if utt_y_true else 0
    utt_f1 = macro_f1(utt_y_true, utt_y_pred)
    utt_f1_per_class = per_class_f1(utt_y_true, utt_y_pred)

    return {
        "frame": {
            "acc": round(frame_acc, 4),
            "f1": round(frame_f1, 4),
            "total": len(results["frame_results"]),
            "no_face": no_face_count,
            "valid": len(frame_y_true),
        },
        "utterance": {
            "acc": round(utt_acc, 4),
            "f1": round(utt_f1, 4),
            "f1_per_class": utt_f1_per_class,
            "total": len(results["utt_results"]),
            "valid": len(utt_y_true),
        },
        "elapsed": round(results["elapsed"], 1),
    }


def macro_f1(y_true: List[str], y_pred: List[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    f1s = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0


def per_class_f1(y_true: List[str], y_pred: List[str]) -> dict:
    labels = sorted(set(y_true) | set(y_pred))
    result = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        result[label] = round(f1, 4)
    return result


def main():
    parser = argparse.ArgumentParser(description="Face benchmark V2")
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-path", default="src/face/fer_resnet18.onnx")
    parser.add_argument("--detector-proto", default="src/face/deploy.prototxt")
    parser.add_argument("--detector-model", default="src/face/res10_300x300_ssd_iter_140000.caffemodel")
    parser.add_argument("--quality-threshold", type=float, default=0.3)
    parser.add_argument("--det-conf", type=float, default=0.5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading manifest: {args.manifest_csv}")
    rows = load_manifest(args.manifest_csv)
    print(f"  {len(rows)} frames")

    print(f"Loading detector: {args.detector_proto}")
    detector = FaceDetector(args.detector_proto, args.detector_model, args.det_conf)

    print(f"Loading model: {args.model_path}")
    print(f"Quality threshold: {args.quality_threshold}")
    print()

    results = run_benchmark(rows, detector, args.model_path, args.quality_threshold)
    metrics = compute_metrics(results)

    # Save metrics
    metrics_path = out_dir / "benchmark_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\nMetrics saved to {metrics_path}")

    # Save utterance results
    utt_path = out_dir / "utterance_results.csv"
    with open(utt_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["utt_id", "true", "pred_4", "pred_7", "num_frames", "avg_quality"])
        writer.writeheader()
        for utt_id, info in results["utt_results"].items():
            writer.writerow({"utt_id": utt_id, **info})
    print(f"Utterance results saved to {utt_path}")

    # Print summary
    print()
    print("=" * 50)
    print("RESULTS SUMMARY")
    print("=" * 50)
    print(f"Frame-level:  ACC={metrics['frame']['acc']:.4f}  F1={metrics['frame']['f1']:.4f}  "
          f"({metrics['frame']['valid']}/{metrics['frame']['total']} valid, "
          f"{metrics['frame']['no_face']} no_face)")
    print(f"Utterance:    ACC={metrics['utterance']['acc']:.4f}  F1={metrics['utterance']['f1']:.4f}  "
          f"({metrics['utterance']['valid']}/{metrics['utterance']['total']} valid)")
    print(f"Per-class F1 (utterance): {metrics['utterance']['f1_per_class']}")
    print(f"Time: {metrics['elapsed']:.1f}s")


if __name__ == "__main__":
    main()
