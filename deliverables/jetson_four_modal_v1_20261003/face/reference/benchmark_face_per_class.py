"""Face 模态分类别能力评测

保留模型原生标签，分析各模型在不同情绪类别上的识别能力。
"""
import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

import cv2
import numpy as np

from src.eval.benchmark_per_class import (
    compute_per_class_metrics,
    save_per_class_results,
    analyzeStrengthsAndWeaknesses,
)


def read_face_rows_from_csv(csv_path: Path) -> List[Dict[str, str]]:
    """读取面部 CSV 文件"""
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def detect_face(detector, frame) -> Optional[Tuple[int, int, int, int]]:
    """检测人脸，返回 (x, y, w, h) 或 None"""
    if isinstance(detector, cv2.CascadeClassifier):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        if len(faces) == 0:
            return None
        return max(faces, key=lambda f: int(f[2] * f[3]))
    else:
        # DNN 检测器 - 返回 (x1,y1,x2,y2)，转换为 (x,y,w,h)
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        detector.setInput(blob)
        det = detector.forward()
        best, best_conf = None, 0
        for i in range(det.shape[2]):
            c = det[0, 0, i, 2]
            if c > 0.3 and c > best_conf:
                box = (det[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
                x1, y1, x2, y2 = box
                best = (x1, y1, x2 - x1, y2 - y1)  # 转换为 (x, y, w, h)
                best_conf = c
        return best


def resolve_hf_snapshot_dir(model_id: str) -> Optional[Path]:
    """Resolve a locally cached Hugging Face snapshot directory for offline runs."""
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
    """Load a transformers image pipeline, preferring a local cached snapshot."""
    from transformers import pipeline

    local_snapshot = resolve_hf_snapshot_dir(model_id)
    if local_snapshot is not None:
        print(f"Using local Hugging Face snapshot for {model_id}: {local_snapshot}")
        return pipeline("image-classification", model=str(local_snapshot))

    # Avoid long proxy retry loops when the model is not cached locally.
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise RuntimeError(f"No local snapshot found for {model_id} while HF_HUB_OFFLINE=1.")

    raise RuntimeError(
        f"No local snapshot found for {model_id}. "
        "This environment cannot currently reach Hugging Face, so download the model first."
    )


def benchmark_face_per_class(
    manifest_csv: str,
    output_dir: str,
    models: Optional[List[str]] = None,
):
    """
    运行 Face 模态分类别评测

    Args:
        manifest_csv: 数据集 manifest CSV 路径
        output_dir: 输出目录
        models: 模型名称列表（可选）
    """
    manifest_path = Path(manifest_csv)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 读取数据集
    rows = read_face_rows_from_csv(manifest_path)
    print(f"Loaded {len(rows)} samples from {manifest_path.name}")

    # 获取数据集名称
    dataset_name = manifest_path.stem.replace("face_", "").replace("_test", "").replace("_train", "").replace("_val", "").replace("_1f", "")

    # 加载人脸检测器（DNN 检测器效果更好）
    detector = None
    if "fer2013" not in dataset_name.lower():
        try:
            import shutil, tempfile
            tmp_dir = Path(tempfile.mkdtemp(prefix="face_det_"))
            shutil.copy2("src/face/deploy.prototxt", tmp_dir / "deploy.prototxt")
            shutil.copy2("src/face/res10_300x300_ssd_iter_140000.caffemodel", tmp_dir / "res10.caffemodel")
            detector = cv2.dnn.readNetFromCaffe(str(tmp_dir / "deploy.prototxt"), str(tmp_dir / "res10.caffemodel"))
            print("Using DNN face detector")
        except Exception as e:
            print(f"DNN detector failed ({e}), falling back to Haar")
            detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    else:
        print("FER2013 dataset detected, skipping face detection")

    # 加载模型
    available_models = {}

    # 检查要加载的模型
    models_to_load = models if models else ["onnx_fer_resnet18", "hsemotion_b0"]

    if "onnx_fer_resnet18" in models_to_load:
        try:
            import onnxruntime as ort
            onnx_path = Path("src/face/fer_resnet18.onnx")
            if not onnx_path.exists():
                onnx_path = Path(__file__).parent.parent.parent / "src" / "face" / "fer_resnet18.onnx"
            session = ort.InferenceSession(
                str(onnx_path),
                providers=["CPUExecutionProvider"]
            )
            available_models["onnx_fer_resnet18"] = {
                "type": "onnx",
                "session": session,
                "input": session.get_inputs()[0].name,
                "output": session.get_outputs()[0].name,
                "labels": ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"],
            }
        except Exception as e:
            print(f"Failed to load onnx_fer_resnet18: {e}")

    if "hsemotion_b0" in models_to_load:
        try:
            from hsemotion.facial_emotions import HSEmotionRecognizer
            rec = HSEmotionRecognizer("enet_b0_8_best_afew", device="cpu")
            available_models["hsemotion_b0"] = {
                "type": "hsemotion",
                "recognizer": rec,
                "labels_map": {
                    "anger": "angry", "happiness": "happy", "sadness": "sad",
                    "surprise": "surprise", "disgust": "disgust", "fear": "fear",
                    "neutral": "neutral", "contempt": "neutral",
                },
            }
        except Exception as e:
            print(f"Failed to load hsemotion_b0: {e}")

    # v3 方案要求的 5 个新模型
    if "damo_vgg19" in models_to_load:
        try:
            from modelscope.pipelines import pipeline
            pipe = pipeline('emotion-recognition', model='damo/cv_vgg19_facial-expression-recognition_fer')
            available_models["damo_vgg19"] = {
                "type": "modelscope",
                "pipeline": pipe,
                "labels_map": {
                    "angry": "angry", "disgust": "disgust", "fear": "fear",
                    "happy": "happy", "sad": "sad", "surprise": "surprise",
                    "neutral": "neutral",
                },
            }
        except Exception as e:
            print(f"Failed to load damo_vgg19: {e}")

    if "trpakov_vit" in models_to_load:
        try:
            pipe = build_transformers_pipeline("trpakov/vit-face-expression")
            available_models["trpakov_vit"] = {
                "type": "transformers",
                "pipeline": pipe,
                "labels_map": {
                    "angry": "angry", "disgust": "disgust", "fear": "fear",
                    "happy": "happy", "sad": "sad", "surprise": "surprise",
                    "neutral": "neutral",
                },
            }
        except Exception as e:
            print(f"Failed to load trpakov_vit: {e}")

    if "mo_thecreator_vit" in models_to_load:
        try:
            pipe = build_transformers_pipeline("mo-thecreator/vit-Facial-Expression-Recognition")
            available_models["mo_thecreator_vit"] = {
                "type": "transformers",
                "pipeline": pipe,
                "labels_map": {
                    "anger": "angry", "angry": "angry", "disgust": "disgust", "fear": "fear",
                    "happy": "happy", "sad": "sad", "surprise": "surprise",
                    "neutral": "neutral",
                },
            }
        except Exception as e:
            print(f"Failed to load mo_thecreator_vit: {e}")

    if "abhilash88" in models_to_load:
        try:
            pipe = build_transformers_pipeline("abhilash88/face-emotion-detection")
            available_models["abhilash88"] = {
                "type": "transformers",
                "pipeline": pipe,
                "labels_map": {
                    "label_0": "angry",     # Angry
                    "label_1": "disgust",   # Disgust
                    "label_2": "fear",      # Fear
                    "label_3": "happy",     # Happy
                    "label_4": "sad",       # Sad
                    "label_5": "surprise",  # Surprise
                    "label_6": "neutral",   # Neutral
                },
            }
        except Exception as e:
            print(f"Failed to load abhilash88: {e}")

    if models is None:
        models = list(available_models.keys())

    all_results = {}
    for model_name in models:
        if model_name not in available_models:
            print(f"Unknown model: {model_name}, skipping")
            continue

        model_info = available_models[model_name]
        print(f"\nEvaluating {model_name}...")

        y_true = []
        y_pred = []
        for row in rows:
            label_eval = row.get("label_eval4") or row.get("label_eval") or row.get("label") or ""
            image_path = row.get("image_path") or row.get("face_path") or ""

            if not label_eval or not image_path:
                continue

            try:
                # 使用 numpy 读取中文路径
                frame = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                # 对于 FER2013 数据集（48x48 图片），跳过人脸检测，直接使用整张图片
                if frame.shape[0] <= 64 and frame.shape[1] <= 64:
                    roi = frame
                elif detector is not None:
                    face_box = detect_face(detector, frame)
                    if face_box is None:
                        continue
                    x, y, w, h = face_box
                    roi = frame[y:y+h, x:x+w]
                else:
                    roi = frame

                if model_info["type"] == "onnx":
                    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                    face = cv2.resize(gray, (48, 48)).astype(np.float32) / 255.0
                    face = (face - 0.5) / 0.5
                    face = face.reshape(1, 1, 48, 48)
                    logits = model_info["session"].run(
                        [model_info["output"]],
                        {model_info["input"]: face}
                    )[0][0]
                    probs = np.exp(logits - max(logits))
                    probs /= probs.sum()
                    pred_idx = int(np.argmax(probs))
                    pred_label = model_info["labels"][pred_idx]
                elif model_info["type"] == "hsemotion":
                    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                    pred_label_raw, _ = model_info["recognizer"].predict_emotions(rgb, logits=True)
                    pred_label = model_info["labels_map"].get(pred_label_raw.lower(), pred_label_raw.lower())
                elif model_info["type"] == "modelscope":
                    # ModelScope pipeline
                    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                    result = model_info["pipeline"](rgb)
                    if isinstance(result, list) and len(result) > 0:
                        pred_label_raw = result[0].get("label", "unknown")
                        pred_label = model_info["labels_map"].get(pred_label_raw.lower(), pred_label_raw.lower())
                    else:
                        continue
                elif model_info["type"] == "transformers":
                    # Transformers pipeline - 需要 PIL Image
                    from PIL import Image
                    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb)
                    result = model_info["pipeline"](pil_img)
                    if isinstance(result, list) and len(result) > 0:
                        pred_label_raw = result[0].get("label", "unknown")
                        pred_label = model_info["labels_map"].get(pred_label_raw.lower(), pred_label_raw.lower())
                    else:
                        continue
                else:
                    continue

                y_true.append(label_eval)
                y_pred.append(pred_label)
            except Exception as e:
                if len(y_true) < 3:  # 只打印前3个错误
                    print(f"Error processing {image_path}: {e}")
                continue

        print(f"  Processed {len(y_true)} samples")

        # 计算分类别指标
        results = compute_per_class_metrics(y_true, y_pred)

        # 分析优势和薄弱类别
        analysis = analyzeStrengthsAndWeaknesses(results)

        # 保存结果
        save_per_class_results(results, output_path, model_name, dataset_name)

        all_results[model_name] = {
            "results": results,
            "analysis": analysis,
        }

        print(f"  Accuracy: {results['overall']['accuracy']:.4f}")
        print(f"  Macro F1: {results['overall']['macro_f1']:.4f}")
        print(f"  UAR: {results['overall']['uar']:.4f}")

    # 保存汇总结果
    summary_file = output_path / f"face_per_class_summary_{dataset_name}.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        summary = {}
        for model_name, data in all_results.items():
            summary[model_name] = {
                "overall": data["results"]["overall"],
                "strengths": data["analysis"]["strengths"],
                "weaknesses": data["analysis"]["weaknesses"],
            }
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to {output_path}")
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Face Per-Class Benchmark")
    parser.add_argument("--manifest-csv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--models", type=str, nargs="+", default=None)
    args = parser.parse_args()

    benchmark_face_per_class(
        manifest_csv=args.manifest_csv,
        output_dir=args.output_dir,
        models=args.models,
    )
