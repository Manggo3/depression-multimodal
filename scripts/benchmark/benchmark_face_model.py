import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


@dataclass
class ModelSpec:
    name: str
    backend: str
    model_ref: str


DEFAULT_MODELS = [
    ModelSpec("onnx_fer_resnet18", "onnx", "face/fer_resnet18.onnx"),
    ModelSpec("onnx_kdef_resnet18_color", "onnx", "face/kdef_resnet18_color.onnx"),
    ModelSpec("deepface_emotion", "deepface", "Emotion"),
    ModelSpec("fer_default", "fer", "default"),
]


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)


def preprocess_gray_face(face_gray: np.ndarray) -> np.ndarray:
    face = cv2.resize(face_gray, (48, 48), interpolation=cv2.INTER_LINEAR)
    face = face.astype(np.float32) / 255.0
    face = np.expand_dims(face, axis=0)
    face = (face - 0.5) / 0.5
    face = np.expand_dims(face, axis=0)
    return face.astype(np.float32)


def get_images(image_dir: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted([p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts])


def load_manifest_labels(manifest_path: str) -> Dict[str, str]:
    if not manifest_path.strip():
        return {}
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    mapping: Dict[str, str] = {}
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if "image_path" in row and "label" in row:
                    mapping[row["image_path"]] = row["label"]
    elif path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data:
            mapping[item["image_path"]] = item["label"]
    else:
        raise ValueError("Manifest must be .csv or .json")
    return mapping


def detect_primary_face(gray: np.ndarray, detector) -> Optional[Tuple[int, int, int, int]]:
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: int(f[2] * f[3]))


def load_onnx_model(model_path: str):
    import onnxruntime as ort

    session = ort.InferenceSession(str(Path(model_path).resolve()), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    params = None
    mem_mb = None
    return session, input_name, output_name, params, mem_mb


def predict_onnx(model_obj, image_path: Path, detector) -> Tuple[str, float, str]:
    session, input_name, output_name = model_obj
    img = cv2.imread(str(image_path))
    if img is None:
        return "error", 0.0, "imread_failed"
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face = detect_primary_face(gray, detector)
    if face is None:
        return "no_face", 0.0, ""
    x, y, w, h = face
    roi = gray[y : y + h, x : x + w]
    if roi.size == 0:
        return "error", 0.0, "empty_face_roi"
    model_input = preprocess_gray_face(roi)
    logits = session.run([output_name], {input_name: model_input})[0][0]
    probs = softmax(logits)
    idx = int(np.argmax(probs))
    return EMOTION_LABELS[idx], float(probs[idx]), ""


def load_deepface_model(model_ref: str):
    try:
        from deepface import DeepFace
    except ImportError as e:
        raise RuntimeError(f"deepface_import_failed: {e}") from e
    return {"DeepFace": DeepFace, "model_ref": model_ref}, None, None


def predict_deepface(model_obj, image_path: Path) -> Tuple[str, float, str]:
    DeepFace = model_obj["DeepFace"]
    try:
        result = DeepFace.analyze(
            img_path=str(image_path),
            actions=["emotion"],
            enforce_detection=False,
            detector_backend="opencv",
        )
        if isinstance(result, list) and result:
            result = result[0]
        emotions = result.get("emotion", {})
        if not emotions:
            return "unknown", 0.0, ""
        label, score = max(emotions.items(), key=lambda x: float(x[1]))
        return str(label), float(score) / 100.0, ""
    except Exception as e:
        return "error", 0.0, str(e)


def load_fer_model(_model_ref: str):
    try:
        from fer import FER
    except ImportError as e:
        raise RuntimeError(f"fer_import_failed: {e}") from e
    return FER(mtcnn=False), None, None


def predict_fer(model_obj, image_path: Path) -> Tuple[str, float, str]:
    img = cv2.imread(str(image_path))
    if img is None:
        return "error", 0.0, "imread_failed"
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    try:
        results = model_obj.detect_emotions(rgb)
    except Exception as e:
        return "error", 0.0, str(e)
    if not results:
        return "no_face", 0.0, ""
    best_face = max(results, key=lambda r: float(sum(r.get("emotions", {}).values())))
    emo = best_face.get("emotions", {})
    if not emo:
        return "unknown", 0.0, ""
    label, score = max(emo.items(), key=lambda x: float(x[1]))
    return str(label), float(score), ""


def normalize_label(raw: str) -> str:
    s = raw.lower().strip()
    if s in {"happiness", "happy", "joy", "positive"}:
        return "happy"
    if s in {"sad", "sadness", "negative"}:
        return "sad"
    if s in {"anger", "angry"}:
        return "angry"
    if s in {"neutral", "none"}:
        return "neutral"
    if s in {"surprise", "surprised"}:
        return "surprise"
    if s in {"disgust"}:
        return "disgust"
    if s in {"fear", "fearful"}:
        return "fear"
    return s


def calc_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, Optional[float]]:
    if not y_true:
        return {"accuracy": None, "macro_f1": None, "weighted_f1": None}
    try:
        from sklearn.metrics import accuracy_score, f1_score
    except ImportError:
        return {"accuracy": None, "macro_f1": None, "weighted_f1": None}
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }


def benchmark_model(
    spec: ModelSpec,
    images: List[Path],
    gt_map: Dict[str, str],
    detector,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    backend_error = ""
    model_obj = None
    params = None
    mem_mb = None
    try:
        if spec.backend == "onnx":
            s, i, o, params, mem_mb = load_onnx_model(spec.model_ref)
            model_obj = (s, i, o)
        elif spec.backend == "deepface":
            model_obj, params, mem_mb = load_deepface_model(spec.model_ref)
        elif spec.backend == "fer":
            model_obj, params, mem_mb = load_fer_model(spec.model_ref)
        else:
            raise ValueError(f"unsupported_backend: {spec.backend}")
    except Exception as e:
        backend_error = f"load_failed: {e}"
    load_s = time.perf_counter() - t0

    details = []
    total_infer = 0.0
    y_true = []
    y_pred = []
    no_face_count = 0

    if not backend_error:
        for p in images:
            t1 = time.perf_counter()
            if spec.backend == "onnx":
                label, score, err = predict_onnx(model_obj, p, detector)
            elif spec.backend == "deepface":
                label, score, err = predict_deepface(model_obj, p)
            else:
                label, score, err = predict_fer(model_obj, p)
            infer_s = time.perf_counter() - t1
            total_infer += infer_s

            if label == "no_face":
                no_face_count += 1
            gt_raw = gt_map.get(str(p), "")
            gt_norm = normalize_label(gt_raw) if gt_raw else ""
            pred_norm = normalize_label(label)
            if gt_norm:
                y_true.append(gt_norm)
                y_pred.append(pred_norm)

            details.append(
                {
                    "image_path": str(p),
                    "infer_seconds": round(infer_s, 6),
                    "pred_label_raw": label,
                    "pred_label_norm": pred_norm,
                    "pred_score": round(float(score), 6),
                    "gt_label_raw": gt_raw,
                    "gt_label_norm": gt_norm,
                    "error": err,
                }
            )

    n = len(images)
    metrics = calc_metrics(y_true, y_pred)
    return {
        "model_name": spec.name,
        "backend": spec.backend,
        "model_ref": spec.model_ref,
        "status": "ok" if not backend_error else "failed",
        "error": backend_error,
        "param_count": params,
        "param_memory_mb": mem_mb,
        "load_seconds": round(load_s, 4),
        "num_images": n,
        "no_face_count": no_face_count,
        "total_infer_seconds": round(total_infer, 4),
        "avg_infer_seconds_per_image": round(total_infer / max(n, 1), 6),
        "images_per_second": round(n / max(total_infer, 1e-6), 4),
        "accuracy": None if metrics["accuracy"] is None else round(metrics["accuracy"], 6),
        "macro_f1": None if metrics["macro_f1"] is None else round(metrics["macro_f1"], 6),
        "weighted_f1": None if metrics["weighted_f1"] is None else round(metrics["weighted_f1"], 6),
        "file_results": details,
    }


def parse_models(models_json: str) -> List[ModelSpec]:
    if not models_json.strip():
        return DEFAULT_MODELS
    data = json.loads(models_json)
    return [ModelSpec(x["name"], x["backend"], x["model_ref"]) for x in data]


def write_summary_csv(rows: List[Dict[str, object]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "model_name",
        "backend",
        "model_ref",
        "status",
        "error",
        "param_count",
        "param_memory_mb",
        "load_seconds",
        "num_images",
        "no_face_count",
        "total_infer_seconds",
        "avg_infer_seconds_per_image",
        "images_per_second",
        "accuracy",
        "macro_f1",
        "weighted_f1",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def main() -> None:
    parser = argparse.ArgumentParser("Benchmark face emotion models on the same image set.")
    parser.add_argument("--image-dir", type=str, default="face/samples")
    parser.add_argument("--manifest-path", type=str, default="", help="Optional csv/json with image_path,label.")
    parser.add_argument("--models-json", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="experiments/face")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image dir not found: {image_dir.resolve()}")
    images = get_images(image_dir)
    if not images:
        raise RuntimeError(f"No images found under: {image_dir.resolve()}")

    gt_map = load_manifest_labels(args.manifest_path)
    models = parse_models(args.models_json)

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise RuntimeError("Cannot load haarcascade_frontalface_default.xml")

    all_results = []
    for m in models:
        print(f"[Benchmark] {m.name} ({m.backend}) ...")
        res = benchmark_model(m, images, gt_map, detector)
        all_results.append(res)
        print(
            f"  status={res['status']}, imgs/s={res['images_per_second']}, "
            f"acc={res['accuracy']}, macro_f1={res['macro_f1']}"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "face_benchmark_summary.csv"
    details_json = out_dir / "face_benchmark_details.json"
    write_summary_csv(all_results, summary_csv)
    details_json.write_text(
        json.dumps(
            {
                "image_dir": str(image_dir.resolve()),
                "num_images": len(images),
                "results": all_results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved summary: {summary_csv.resolve()}")
    print(f"Saved details: {details_json.resolve()}")


if __name__ == "__main__":
    main()
