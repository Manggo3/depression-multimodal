"""
阶段 2 快速 benchmark：在 EmotionTalk test 帧集上运行已有 4 模型。
支持 --max-samples 控制样本量。
"""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

EMOTION_LABELS_7 = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
EVAL_LABELS_4 = {"angry", "happy", "neutral", "sad"}

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def normalize_label(raw: str) -> str:
    s = raw.lower().strip()
    mapping = {
        "happiness": "happy", "joy": "happy",
        "sadness": "sad",
        "anger": "angry",
        "surprise": "surprised",
        "fearful": "fear",
        "disgusted": "disgust",
        "none": "neutral",
    }
    return mapping.get(s, s)


def map_7to4(label: str) -> Optional[str]:
    norm = normalize_label(label)
    return norm if norm in EVAL_LABELS_4 else None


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


def preprocess_color_face(face_bgr: np.ndarray) -> np.ndarray:
    """KFED 模型：224x224 彩色输入 (BGR→RGB, normalize)。"""
    face = cv2.resize(face_bgr, (224, 224), interpolation=cv2.INTER_LINEAR)
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = face.astype(np.float32) / 255.0
    face = np.transpose(face, (2, 0, 1))  # HWC → CHW
    face = np.expand_dims(face, axis=0)   # (1, 3, 224, 224)
    return face.astype(np.float32)


def detect_primary_face(gray: np.ndarray, detector) -> Optional[Tuple[int, int, int, int]]:
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                       minSize=(40, 40), flags=cv2.CASCADE_SCALE_IMAGE)
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: int(f[2] * f[3]))


# ── ONNX Model ──
def load_onnx(model_path: str):
    import onnxruntime as ort
    session = ort.InferenceSession(str(Path(model_path).resolve()), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    return (session, input_name, output_name)


def imread_robust(image_path: Path):
    """绕过 cv2.imread 的中文路径问题。"""
    data = image_path.read_bytes()
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def predict_onnx_fer(model_obj, image_path: Path, detector) -> Tuple[str, float, str]:
    """FER model: grayscale 48x48 input."""
    session, input_name, output_name = model_obj
    img = imread_robust(image_path)
    if img is None:
        return "error", 0.0, "imread_failed"
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face = detect_primary_face(gray, detector)
    if face is None:
        return "no_face", 0.0, ""
    x, y, w, h = face
    roi = gray[y: y + h, x: x + w]
    if roi.size == 0:
        return "error", 0.0, "empty_roi"
    model_input = preprocess_gray_face(roi)
    logits = session.run([output_name], {input_name: model_input})[0][0]
    probs = softmax(logits)
    idx = int(np.argmax(probs))
    return EMOTION_LABELS_7[idx], float(probs[idx]), ""


def predict_onnx_kdef(model_obj, image_path: Path, detector) -> Tuple[str, float, str]:
    """KDEF model: color 224x224 input."""
    session, input_name, output_name = model_obj
    img = imread_robust(image_path)
    if img is None:
        return "error", 0.0, "imread_failed"
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face = detect_primary_face(gray, detector)
    if face is None:
        return "no_face", 0.0, ""
    x, y, w, h = face
    roi_bgr = img[y: y + h, x: x + w]
    if roi_bgr.size == 0:
        return "error", 0.0, "empty_roi"
    model_input = preprocess_color_face(roi_bgr)
    logits = session.run([output_name], {input_name: model_input})[0][0]
    probs = softmax(logits)
    idx = int(np.argmax(probs))
    return EMOTION_LABELS_7[idx], float(probs[idx]), ""


# ── DeepFace ──
def load_deepface():
    from deepface import DeepFace
    return DeepFace


def predict_deepface(deepface_module, image_path: Path) -> Tuple[str, float, str]:
    try:
        # DeepFace 拒绝中文路径，改用 numpy 数组传参
        img = imread_robust(image_path)
        if img is None:
            return "error", 0.0, "imread_failed"
        result = deepface_module.analyze(
            img_path=img, actions=["emotion"],
            enforce_detection=False, detector_backend="opencv")
        if isinstance(result, list) and result:
            result = result[0]
        if not result or not isinstance(result, dict):
            return "error", 0.0, "empty_result"
        # 优先使用 dominant_emotion
        dominant = result.get("dominant_emotion", "")
        emotions = result.get("emotion", {})
        if dominant and dominant in emotions:
            return str(dominant), float(emotions[dominant]) / 100.0, ""
        if emotions:
            label, score = max(emotions.items(), key=lambda x: float(x[1]))
            return str(label), float(score) / 100.0, ""
        return "no_face", 0.0, ""
    except Exception as e:
        return "error", 0.0, str(e)[:100]


# ── FER ──
def load_fer():
    from fer import FER
    return FER(mtcnn=False)


def predict_fer(fer_model, image_path: Path) -> Tuple[str, float, str]:
    img = imread_robust(image_path)
    if img is None:
        return "error", 0.0, "imread_failed"
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    try:
        results = fer_model.detect_emotions(rgb)
    except Exception as e:
        return "error", 0.0, str(e)[:100]
    if not results:
        return "no_face", 0.0, ""
    best_face = max(results, key=lambda r: float(sum(r.get("emotions", {}).values())))
    emo = best_face.get("emotions", {})
    if not emo:
        return "unknown", 0.0, ""
    label, score = max(emo.items(), key=lambda x: float(x[1]))
    return str(label), float(score), ""


def calc_metrics(y_true, y_pred, labels):
    from sklearn.metrics import accuracy_score, f1_score, classification_report
    valid = [(t, p) for t, p in zip(y_true, y_pred) if p is not None]
    if not valid:
        return {"accuracy": 0.0, "macro_f1": 0.0, "per_class": {}}
    yt, yp = zip(*valid)
    report = classification_report(yt, yp, labels=labels, zero_division=0, output_dict=True)
    return {
        "accuracy": accuracy_score(yt, yp),
        "macro_f1": f1_score(yt, yp, average="macro", zero_division=0),
        "per_class": {lbl: report[lbl]["f1-score"] for lbl in labels},
        "num_valid": len(valid),
    }


def run_model(name, model_loader, predictor, images, labels_7, labels_4, detector, needs_detector=True):
    print(f"\n[{name}] Loading...")
    t0 = time.perf_counter()
    try:
        model = model_loader()
        load_s = time.perf_counter() - t0
    except Exception as e:
        print(f"  FAILED to load: {e}")
        return None

    print(f"  Loaded in {load_s:.1f}s, running {len(images)} images...")

    y_true_7, y_pred_7 = [], []
    y_true_4, y_pred_4 = [], []
    no_face = 0
    error = 0
    total_infer = 0.0

    for i, img_path in enumerate(images):
        t1 = time.perf_counter()
        if needs_detector:
            raw_label, score, err = predictor(model, img_path, detector)
        else:
            raw_label, score, err = predictor(model, img_path)
        infer_s = time.perf_counter() - t1
        total_infer += infer_s

        if raw_label == "no_face":
            no_face += 1
        elif raw_label == "error":
            error += 1
        else:
            pred_norm = normalize_label(raw_label)
            gt_7 = labels_7[i]
            gt_4 = labels_4[i]
            y_true_7.append(gt_7)
            y_pred_7.append(pred_norm)
            if gt_4:
                pred_4 = map_7to4(pred_norm)
                y_true_4.append(gt_4)
                y_pred_4.append(pred_4)

        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(images)}")

    metrics_7 = calc_metrics(y_true_7, y_pred_7, EMOTION_LABELS_7)
    metrics_4 = calc_metrics(y_true_4, y_pred_4, list(EVAL_LABELS_4))

    n = len(images)
    result = {
        "model": name,
        "load_seconds": round(load_s, 1),
        "num_images": n,
        "no_face": no_face,
        "error": error,
        "face_detection_rate": round((n - no_face) / n, 4) if n else 0,
        "total_infer_seconds": round(total_infer, 1),
        "avg_infer_seconds": round(total_infer / n, 4) if n else 0,
        "fps": round(n / total_infer, 1) if total_infer > 0 else 0,
        "acc_7class": round(metrics_7["accuracy"], 4),
        "f1_7class": round(metrics_7["macro_f1"], 4),
        "f1_per_class_7": {k: round(v, 4) for k, v in metrics_7["per_class"].items()},
        "acc_4class": round(metrics_4["accuracy"], 4),
        "f1_4class": round(metrics_4["macro_f1"], 4),
        "f1_per_class_4": {k: round(v, 4) for k, v in metrics_4["per_class"].items()},
    }
    print(f"  ACC_7={result['acc_7class']:.4f}  F1_7={result['f1_7class']:.4f}  "
          f"ACC_4={result['acc_4class']:.4f}  F1_4={result['f1_4class']:.4f}  "
          f"no_face={no_face}  fps={result['fps']}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--models", type=str, default="all",
                        help="Comma-separated: onnx_fer,onnx_kdef,deepface,fer or 'all'")
    parser.add_argument("--out-dir", type=str, default="experiments/face/emotiontalk_frame")
    args = parser.parse_args()

    # 加载 test manifest（7 类）
    manifest = PROJECT_ROOT / "datasets/emotiontalk/manifests/face_emotiontalk_7class_test.csv"
    with manifest.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if args.max_samples and args.max_samples > 0:
        rows = rows[:args.max_samples]

    images = [Path(r["image_path"]) for r in rows]
    labels_7 = [r["label_raw7"].strip().lower() for r in rows]
    labels_4 = [r["label_eval4"].strip().lower() for r in rows]

    # 验证图片存在
    missing = sum(1 for p in images if not p.exists())
    print(f"Test set: {len(images)} images, {missing} missing")
    if missing > 0:
        print("[WARN] Some images are missing!")

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    model_list = args.models.split(",") if args.models != "all" else [
        "onnx_fer", "onnx_kdef", "deepface", "fer"
    ]
    results = []

    for m in model_list:
        if m == "onnx_fer":
            r = run_model("onnx_fer_resnet18",
                          lambda: load_onnx(str(PROJECT_ROOT / "src/face/fer_resnet18.onnx")),
                          predict_onnx_fer, images, labels_7, labels_4, detector)
        elif m == "onnx_kdef":
            r = run_model("onnx_kdef_resnet18_color",
                          lambda: load_onnx(str(PROJECT_ROOT / "src/face/kdef_resnet18_color.onnx")),
                          predict_onnx_kdef, images, labels_7, labels_4, detector)
        elif m == "deepface":
            r = run_model("deepface_emotion", load_deepface, predict_deepface,
                          images, labels_7, labels_4, detector, needs_detector=False)
        elif m == "fer":
            r = run_model("fer_default", load_fer, predict_fer,
                          images, labels_7, labels_4, detector, needs_detector=False)
        if r:
            results.append(r)

    # 保存结果
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Summary CSV
    summary_fields = [
        "model", "load_seconds", "num_images", "no_face", "error",
        "face_detection_rate", "total_infer_seconds", "avg_infer_seconds", "fps",
        "acc_7class", "f1_7class", "acc_4class", "f1_4class",
    ]
    summary_csv = out_dir / "face_benchmark_summary.csv"
    with summary_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            row = {k: r[k] for k in summary_fields}
            writer.writerow(row)
    print(f"\n[Saved] {summary_csv}")

    # Details JSON
    detail_json = out_dir / "face_benchmark_details.json"
    detail_json.write_text(json.dumps({
        "manifest": str(manifest),
        "num_images": len(images),
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved] {detail_json}")

    # Print summary table
    print(f"\n{'Model':<35} {'ACC_7':>8} {'F1_7':>8} {'ACC_4':>8} {'F1_4':>8} {'no_face':>8} {'FPS':>8}")
    print("-" * 85)
    for r in results:
        print(f"{r['model']:<35} {r['acc_7class']:>8.4f} {r['f1_7class']:>8.4f} "
              f"{r['acc_4class']:>8.4f} {r['f1_4class']:>8.4f} {r['no_face']:>8} {r['fps']:>8.1f}")

    print("\n[DONE]")


if __name__ == "__main__":
    main()
