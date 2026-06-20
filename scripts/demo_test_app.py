"""多模态情绪识别实测工具（全模型同时评测版）

Usage:
    conda activate lq_fptan
    pip install websockets cryptography
    python scripts/demo_test_app.py

浏览器打开: https://localhost:8766
局域网访问: https://<本机IP>:8766

麦克风使用说明:
    1. Chrome 地址栏输入: chrome://flags/#allow-insecure-localhost
    2. 将 'Allow invalid certificates for resources loaded from localhost' 设为 Enabled
    3. 重启 Chrome
    4. 访问 https://localhost:8766，点击'高级'→'继续访问'
    5. 点击地址栏锁图标，将麦克风设为'允许'
"""
import asyncio
import base64
import ipaddress
import json
import os
import signal
import ssl
import sys
import threading
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

# Set offline mode BEFORE any imports
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import cv2
import numpy as np
import websockets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Adjacency matrix builder
# ============================================================

def build_adjacency_matrix(num_joints, edges):
    a_self = np.eye(num_joints, dtype=np.float32)
    a_neigh = np.zeros((num_joints, num_joints), dtype=np.float32)
    if edges is not None:
        for edge in edges:
            if isinstance(edge, (list, tuple)) and len(edge) == 2:
                i, j = int(edge[0]), int(edge[1])
                if 0 <= i < num_joints and 0 <= j < num_joints:
                    a_neigh[i][j] = 1.0
                    a_neigh[j][i] = 1.0
    deg = np.sum(a_neigh, axis=1, keepdims=True)
    deg[deg == 0] = 1.0
    a_neigh_norm = a_neigh / deg
    return np.stack([a_self, a_neigh_norm, a_neigh], axis=0)


# ============================================================
# Face models
# ============================================================

_face_models = {}
_face_tmp_dirs = []  # Track temporary directories for cleanup


def load_all_face_models():
    """Load all face models at startup. Returns count of loaded models."""
    import shutil, tempfile

    # Detector
    tmp_dir = Path(tempfile.mkdtemp(prefix="face_det_"))
    _face_tmp_dirs.append(tmp_dir)  # Track for cleanup
    shutil.copy2(PROJECT_ROOT / "src" / "face" / "deploy.prototxt", tmp_dir / "deploy.prototxt")
    shutil.copy2(PROJECT_ROOT / "src" / "face" / "res10_300x300_ssd_iter_140000.caffemodel", tmp_dir / "res10.caffemodel")
    detector = cv2.dnn.readNetFromCaffe(str(tmp_dir / "deploy.prototxt"), str(tmp_dir / "res10.caffemodel"))

    # ONNX fer_resnet18
    import onnxruntime as ort
    session = ort.InferenceSession(
        str(PROJECT_ROOT / "src" / "face" / "fer_resnet18.onnx"),
        providers=["CPUExecutionProvider"]
    )
    _face_models["onnx_fer_resnet18"] = {
        "detector": detector,
        "session": session,
        "input": session.get_inputs()[0].name,
        "output": session.get_outputs()[0].name,
        "labels": ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"],
    }

    # HSEmotion B0
    import torch
    _orig_torch_load = torch.load
    def _patched_torch_load(*a, **kw):
        kw.setdefault("weights_only", False)
        kw.setdefault("map_location", torch.device("cpu"))
        return _orig_torch_load(*a, **kw)

    try:
        torch.load = _patched_torch_load
        from hsemotion.facial_emotions import HSEmotionRecognizer
        rec = HSEmotionRecognizer("enet_b0_8_best_afew", device="cpu")
        _face_models["hsemotion_b0"] = {
            "detector": detector,
            "recognizer": rec,
            "labels_map": {
                "anger": "angry", "happiness": "happy", "sadness": "sad",
                "surprise": "surprise", "disgust": "disgust", "fear": "fear",
                "neutral": "neutral", "contempt": "neutral",
            },
        }

        # HSEmotion B2
        try:
            rec2 = HSEmotionRecognizer("enet_b2_8", device="cpu")
            _face_models["hsemotion_b2"] = {
                "detector": detector,
                "recognizer": rec2,
                "labels_map": {
                    "anger": "angry", "happiness": "happy", "sadness": "sad",
                    "surprise": "surprise", "disgust": "disgust", "fear": "fear",
                    "neutral": "neutral", "contempt": "neutral",
                },
            }
        except Exception as e:
            pass  # Silently skip if not available
    finally:
        # Restore original torch.load
        torch.load = _orig_torch_load

    # DeepFace Emotion
    try:
        from deepface import DeepFace
        _face_models["deepface_emotion"] = {
            "DeepFace": DeepFace,
            "detector": detector,
        }
    except (ImportError, Exception):
        pass  # Silently skip if not available

    # FER Default
    try:
        from fer import FER
        fer_obj = FER(mtcnn=False)
        _face_models["fer_default"] = {
            "fer": fer_obj,
            "detector": detector,
        }
    except (ImportError, Exception):
        pass  # Silently skip if not available

    # mo_thecreator_vit (推荐模型)
    try:
        from transformers import pipeline as hf_pipeline
        _face_models["mo_thecreator_vit"] = {
            "detector": detector,
            "pipeline": hf_pipeline("image-classification", model="mo-thecreator/vit-Facial-Expression-Recognition"),
            "labels_map": {
                "angry": "angry", "anger": "angry", "disgust": "disgust", "fear": "fear",
                "happy": "happy", "sad": "sad", "surprise": "surprise", "neutral": "neutral",
            },
        }
    except Exception:
        pass  # Silently skip if not available

    # trpakov_vit (备选推荐模型)
    try:
        from transformers import pipeline as hf_pipeline
        _face_models["trpakov_vit"] = {
            "detector": detector,
            "pipeline": hf_pipeline("image-classification", model="trpakov/vit-face-expression"),
            "labels_map": {
                "angry": "angry", "disgust": "disgust", "fear": "fear",
                "happy": "happy", "sad": "sad", "surprise": "surprise", "neutral": "neutral",
            },
        }
    except Exception:
        pass  # Silently skip if not available

    return len(_face_models)


def detect_face(detector, frame):
    """Detect face in frame, return (x1,y1,x2,y2) or None."""
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    detector.setInput(blob)
    det = detector.forward()
    best, best_conf = None, 0
    for i in range(det.shape[2]):
        c = det[0, 0, i, 2]
        if c > 0.3 and c > best_conf:
            box = (det[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
            # Clamp coordinates to image boundaries
            x1 = max(0, box[0])
            y1 = max(0, box[1])
            x2 = min(w, box[2])
            y2 = min(h, box[3])
            # Ensure valid box
            if x2 > x1 and y2 > y1:
                best = (x1, y1, x2, y2)
                best_conf = c
    return best


def predict_face_all(frame):
    """Run all face models on frame, return {model: {label, conf, probs}}."""
    results = {}
    detector = _face_models.get("onnx_fer_resnet18", {}).get("detector")
    if detector is None:
        return results

    face_box = detect_face(detector, frame)
    if face_box is None:
        return {"no_face": {"label": "no_face", "conf": 0, "probs": {}}}

    x1, y1, x2, y2 = face_box
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return {"no_face": {"label": "no_face", "conf": 0, "probs": {}}}

    # ONNX fer_resnet18
    m = _face_models.get("onnx_fer_resnet18")
    if m:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        f = cv2.resize(gray, (48, 48)).astype(np.float32) / 255.0
        f = (f - 0.5) / 0.5
        f = f.reshape(1, 1, 48, 48)
        logits = m["session"].run([m["output"]], {m["input"]: f})[0][0]
        probs = np.exp(logits - max(logits))
        probs /= probs.sum()
        idx = int(np.argmax(probs))
        results["onnx_fer_resnet18"] = {
            "label": m["labels"][idx],
            "conf": float(probs[idx]),
            "probs": {l: round(float(p), 4) for l, p in zip(m["labels"], probs)},
        }

    # HSEmotion B0 and B2
    for model_name in ["hsemotion_b0", "hsemotion_b2"]:
        m = _face_models.get(model_name)
        if m:
            try:
                rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                pred_label = m["recognizer"].predict_emotions(rgb, logits=True)
                # Handle both string and tuple returns
                if isinstance(pred_label, tuple):
                    pred_label = pred_label[0]
                label = m["labels_map"].get(pred_label.lower(), pred_label.lower())
                all_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
                results[model_name] = {
                    "label": label,
                    "conf": 1.0,
                    "probs": {l: (1.0 if l == label else 0.0) for l in all_labels},
                }
            except Exception as e:
                results[model_name] = {"label": "error", "conf": 0, "probs": {}}

    # DeepFace Emotion
    m = _face_models.get("deepface_emotion")
    if m:
        tmp_path = None
        try:
            DeepFace = m["DeepFace"]
            # Save roi to temp file for DeepFace
            import tempfile
            tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            tmp_path = tmp.name
            cv2.imwrite(tmp_path, roi)
            tmp.close()
            result = DeepFace.analyze(
                img_path=tmp_path,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend="opencv",
            )
            if isinstance(result, list) and result:
                result = result[0]
            emotions = result.get("emotion", {})
            if emotions:
                label, score = max(emotions.items(), key=lambda x: float(x[1]))
                all_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
                probs = {l: round(float(emotions.get(l, 0)) / 100.0, 4) for l in all_labels}
                results["deepface_emotion"] = {
                    "label": label.lower(),
                    "conf": float(score) / 100.0,
                    "probs": probs,
                }
        except Exception as e:
            results["deepface_emotion"] = {"label": "error", "conf": 0, "probs": {}}
        finally:
            # Ensure temp file is cleaned up
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)

    # FER Default
    m = _face_models.get("fer_default")
    if m:
        try:
            fer_obj = m["fer"]
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            fer_results = fer_obj.detect_emotions(rgb)
            if fer_results:
                best_face = max(fer_results, key=lambda r: float(sum(r.get("emotions", {}).values())))
                emo = best_face.get("emotions", {})
                if emo:
                    label, score = max(emo.items(), key=lambda x: float(x[1]))
                    all_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
                    probs = {l: round(float(emo.get(l, 0)), 4) for l in all_labels}
                    results["fer_default"] = {
                        "label": label.lower(),
                        "conf": float(score),
                        "probs": probs,
                    }
        except Exception as e:
            results["fer_default"] = {"label": "error", "conf": 0, "probs": {}}

    # mo_thecreator_vit (推荐模型)
    m = _face_models.get("mo_thecreator_vit")
    if m:
        try:
            from PIL import Image
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            result = m["pipeline"](pil_img)
            if isinstance(result, list) and result:
                pred = result[0]
                label_raw = pred.get("label", "unknown").lower()
                label = m["labels_map"].get(label_raw, label_raw)
                conf = float(pred.get("score", 0))
                all_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
                # Build probs from all results
                probs = {}
                for r in result:
                    l = m["labels_map"].get(r["label"].lower(), r["label"].lower())
                    probs[l] = round(float(r.get("score", 0)), 4)
                results["mo_thecreator_vit"] = {
                    "label": label,
                    "conf": conf,
                    "probs": probs,
                }
        except Exception as e:
            results["mo_thecreator_vit"] = {"label": "error", "conf": 0, "probs": {}}

    # trpakov_vit (备选推荐模型)
    m = _face_models.get("trpakov_vit")
    if m:
        try:
            from PIL import Image
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            result = m["pipeline"](pil_img)
            if isinstance(result, list) and result:
                pred = result[0]
                label_raw = pred.get("label", "unknown").lower()
                label = m["labels_map"].get(label_raw, label_raw)
                conf = float(pred.get("score", 0))
                all_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
                probs = {}
                for r in result:
                    l = m["labels_map"].get(r["label"].lower(), r["label"].lower())
                    probs[l] = round(float(r.get("score", 0)), 4)
                results["trpakov_vit"] = {
                    "label": label,
                    "conf": conf,
                    "probs": probs,
                }
        except Exception as e:
            results["trpakov_vit"] = {"label": "error", "conf": 0, "probs": {}}

    return results


# ============================================================
# Pose models
# ============================================================

_pose_models = {}
_pose_buffer = []
_mp_pose = None  # Reuse MediaPipe Pose instance


def load_all_pose_models():
    """Load all pose models at startup. Returns count of loaded models."""
    import torch

    # Save original torch.load and patch temporarily
    _orig_torch_load = torch.load
    def _patched_torch_load(*a, **kw):
        kw.setdefault("weights_only", False)
        kw.setdefault("map_location", torch.device("cpu"))
        return _orig_torch_load(*a, **kw)

    try:
        torch.load = _patched_torch_load
        ckpt_dir = PROJECT_ROOT / "experiments" / "pose" / "benchmark"
        ckpt_map = {
            "stgcn": "emotiontalk_stgcn/best_model.pt",
            "bilstm": "emotiontalk_bilstm/best_model.pt",
            "agcn": "emotiontalk_agcn/best_model.pt",
            "ctrgcn": "emotiontalk_ctrgcn/best_model.pt",
        }

        for name, rel in ckpt_map.items():
            p = ckpt_dir / rel
            if not p.exists():
                continue  # Silently skip if not found

            try:
                ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
                if "model_state" in ckpt:
                    sd = ckpt["model_state"]
                elif "state_dict" in ckpt:
                    sd = ckpt["state_dict"]
                else:
                    sd = ckpt
                l2i = ckpt.get("label2id", {"ang": 0, "sad": 1, "neu": 2, "hap": 3})
                i2l = {v: k for k, v in l2i.items()}
                num_joints = ckpt.get("num_joints", 33)
                in_channels = ckpt.get("in_channels", 4)
                dropout = ckpt.get("dropout", 0.5)
                edges = ckpt.get("edges")
                clean = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}

                if name == "stgcn":
                    from src.pose.models.train_stgcn import STGCNEmotion
                    adj = torch.from_numpy(build_adjacency_matrix(num_joints, edges)[:2]).float()
                    m = STGCNEmotion(in_channels=in_channels, num_classes=len(l2i), dropout=dropout, num_joints=num_joints, adjacency=adj)
                elif name == "bilstm":
                    from src.pose.models.train_bilstm import BiLSTMEmotion
                    m = BiLSTMEmotion(input_dim=num_joints * in_channels, hidden_dim=96, num_layers=2, num_classes=len(l2i), dropout=dropout)
                elif name == "agcn":
                    from src.pose.models.train_agcn import AGCNEmotion
                    adj = build_adjacency_matrix(num_joints, edges)
                    m = AGCNEmotion(in_channels=in_channels, num_classes=len(l2i), num_joints=num_joints, adjacency=adj)
                elif name == "ctrgcn":
                    from src.pose.models.train_ctrgcn import CTRGCNEmotion
                    adj = build_adjacency_matrix(num_joints, edges)
                    m = CTRGCNEmotion(in_channels=in_channels, num_classes=len(l2i), num_joints=num_joints, adjacency=adj)
                else:
                    continue

                m.load_state_dict(clean, strict=False)
                m.eval()
                _pose_models[name] = {"model": m, "i2l": i2l, "num_joints": num_joints, "in_channels": in_channels}
            except Exception:
                pass  # Silently skip on error

    finally:
        torch.load = _orig_torch_load

    return len(_pose_models)


def predict_pose_all(frame):
    """Run all pose models on frame, return {model: {label, conf, probs}}."""
    global _pose_buffer, _mp_pose
    import torch
    import mediapipe as mp

    # Try to create/reuse MediaPipe Pose instance
    try:
        if _mp_pose is None:
            _mp_pose = mp.solutions.pose.Pose(
                static_image_mode=False, model_complexity=1,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
    except (AttributeError, RuntimeError) as e:
        # protobuf version conflict - cannot use mediapipe
        _mp_pose = None
        return {"error": {"label": f"mediapipe unavailable: {type(e).__name__}", "conf": 0, "probs": {}}}

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = _mp_pose.process(rgb)
    kp = np.zeros((33, 4), dtype=np.float32)
    if result.pose_landmarks:
        for i, lm in enumerate(result.pose_landmarks.landmark):
            kp[i] = [lm.x, lm.y, lm.z, lm.visibility]
        mp.solutions.drawing_utils.draw_landmarks(
            frame, result.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)

    _pose_buffer.append(kp)
    if len(_pose_buffer) > 256:
        _pose_buffer[:] = _pose_buffer[-256:]

    if len(_pose_buffer) < 16:
        return {}

    # Ensure consistent sequence length for all models (use last 64 frames)
    target_len = 64
    seq = np.stack(_pose_buffer[-target_len:])
    results = {}

    for name, info in _pose_models.items():
        model = info["model"]
        i2l = info["i2l"]
        num_joints = info["num_joints"]
        try:
            with torch.no_grad():
                x = torch.from_numpy(seq).float()
                if name == "bilstm":
                    x = x.unsqueeze(0).view(1, -1, num_joints * 4)
                elif name in ("agcn", "ctrgcn"):
                    x = x.unsqueeze(0).permute(0, 3, 1, 2).unsqueeze(-1)
                else:
                    x = x.unsqueeze(0).permute(0, 3, 1, 2)
                logits = model(x)
                pa = torch.softmax(logits, dim=1).numpy()[0]
                idx = int(np.argmax(pa))
                label = i2l.get(idx, str(idx))
                conf = float(pa[idx])
                probs = {i2l.get(i, str(i)): round(float(p), 4) for i, p in enumerate(pa)}
                results[name] = {"label": label, "conf": conf, "probs": probs}
        except Exception as e:
            results[name] = {"label": f"error", "conf": 0, "probs": {}}

    return results


# ============================================================
# Text models
# ============================================================

_text_pipelines = {}


def load_all_text_models():
    """Load all text models at startup. Returns count of loaded models."""
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    try:
        from transformers import pipeline
    except (ImportError, RuntimeError) as e:
        # RuntimeError covers protobuf version conflicts (e.g. TF vs mediapipe)
        print(f"[TEXT] transformers import failed: {type(e).__name__}")
        return 0

    models = {
        "Chinese-Emotion": "Johnson8187/Chinese-Emotion",
        "Erlangshen-110M": "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment",
        "BERT-tiny-zh": "uer/roberta-base-finetuned-cluener2020-chinese",
        "MacBERT-zh": "hfl/chinese-macbert-base",
        "BERT-base-zh": "bert-base-chinese",
        "chinese-roberta-wwm-ext": "hfl/chinese-roberta-wwm-ext",
    }
    for name, model_id in models.items():
        # Check if model is cached (look for model files in snapshots)
        cache_dir = Path(os.path.expanduser(f"~/.cache/huggingface/hub/models--{model_id.replace('/', '--')}"))
        if not cache_dir.exists():
            continue  # Silently skip
        # Check if snapshots have actual model files
        snapshots = cache_dir / "snapshots"
        has_model = False
        if snapshots.exists():
            for snap in snapshots.iterdir():
                if snap.is_dir():
                    for f in snap.iterdir():
                        if f.suffix in (".safetensors", ".bin", ".pt", ".pth"):
                            has_model = True
                            break
        if not has_model:
            continue  # Silently skip
        try:
            _text_pipelines[name] = pipeline(
                "text-classification",
                model=model_id,
                top_k=None,
                function_to_apply="sigmoid"
            )
        except TypeError:
            # Fallback for older transformers versions
            try:
                _text_pipelines[name] = pipeline(
                    "text-classification",
                    model=model_id,
                    return_all_scores=True
                )
            except Exception:
                pass  # Silently skip
        except Exception:
            pass  # Silently skip

    return len(_text_pipelines)


# Chinese-Emotion label mapping (LABEL_0 -> Chinese emotion name)
# Based on the model's official definition: https://huggingface.co/Johnson8187/Chinese-Emotion
_CHINESE_EMOTION_LABELS = {
    "LABEL_0": "平淡",    # Neutral tone
    "LABEL_1": "关切",    # Concerned tone
    "LABEL_2": "开心",    # Happy tone
    "LABEL_3": "愤怒",    # Angry tone
    "LABEL_4": "悲伤",    # Sad tone
    "LABEL_5": "疑问",    # Questioning tone
    "LABEL_6": "惊奇",    # Surprised tone
    "LABEL_7": "厌恶",    # Disgusted tone
}

# Erlangshen label mapping
_ERLANGSHEN_LABELS = {
    "positive": "积极",
    "negative": "消极",
    "neutral": "中性",
}

# WJL110 label mapping (基于模型官方定义: https://huggingface.co/WJL110/emotion-classifier)
_WJL110_LABELS = {
    "LABEL_0": "快乐",    # 快乐
    "LABEL_1": "愤怒",    # 愤怒
    "LABEL_2": "悲伤",    # 悲伤
}


def predict_text_all(text):
    """Run all text models on text, return {model: {label, conf, probs}}."""
    results = {}
    for name, p in _text_pipelines.items():
        try:
            out = p(text)

            # Handle different output formats from different transformers versions
            # Format 1: [{"label": "xxx", "score": 0.x}] (single sample)
            # Format 2: [[{"label": "xxx", "score": 0.x}]] (batch or return_all_scores)
            # Format 3: {"label": "xxx", "score": 0.x} (single result without list)
            if isinstance(out, dict):
                out = [out]
            elif isinstance(out, list) and len(out) > 0 and isinstance(out[0], list):
                out = out[0]

            if not out:
                results[name] = {"label": "no output", "conf": 0, "probs": {}}
                continue

            best = max(out, key=lambda x: x.get("score", 0))

            # Map labels to Chinese
            if name == "Chinese-Emotion":
                label_map = _CHINESE_EMOTION_LABELS
            elif name == "Erlangshen-110M":
                label_map = _ERLANGSHEN_LABELS
            elif name == "WJL110":
                label_map = _WJL110_LABELS
            else:
                label_map = {}

            probs = {}
            for r in out:
                mapped_label = label_map.get(r["label"], r["label"])
                probs[mapped_label] = round(r["score"], 4)

            mapped_best_label = label_map.get(best["label"], best["label"])
            results[name] = {"label": mapped_best_label, "conf": float(best["score"]), "probs": probs}
        except Exception as e:
            results[name] = {"label": f"error: {type(e).__name__}: {e}", "conf": 0, "probs": {}}
    return results


# ============================================================
# Audio models
# ============================================================

_audio_models = {}


def load_all_audio_models():
    """Load all audio models at startup. Returns count of loaded models."""
    try:
        from funasr import AutoModel
        # emotion2vec models
        for name in ["emotion2vec_plus_base", "emotion2vec_plus_large"]:
            try:
                # Check if model is cached locally
                model_dir = Path(os.path.expanduser(f"~/.cache/modelscope/hub/models/iic/{name}"))
                if model_dir.exists() and (model_dir / "model.pt").exists():
                    _audio_models[name] = AutoModel(model=f"iic/{name}", trust_remote_code=True, disable_update=True)
            except Exception:
                pass  # Silently skip

        # SenseVoice Small
        try:
            model_dir = Path(os.path.expanduser("~/.cache/modelscope/hub/models/iic/SenseVoiceSmall"))
            if model_dir.exists():
                _audio_models["sensevoice_small"] = AutoModel(
                    model="iic/SenseVoiceSmall",
                    trust_remote_code=True,
                    disable_update=True
                )
        except Exception:
            pass  # Silently skip
    except (ImportError, Exception):
        pass  # Silently skip

    return len(_audio_models)


def predict_audio_all(audio_path):
    """Run all audio models on audio, return {model: {label, conf, probs}}."""
    results = {}

    if not _audio_models:
        results["warning"] = {
            "label": "音频模型未加载",
            "conf": 0,
            "probs": {"请运行": 1.0},
            "hint": "python -c \"from funasr import AutoModel; AutoModel(model='iic/emotion2vec_plus_base')\""
        }
        return results

    for name, model in _audio_models.items():
        try:
            out = model.generate(input=audio_path, batch_size_s=300)
            if out and len(out) > 0:
                # Parse output based on model type
                if name == "sensevoice_small":
                    # SenseVoice returns text with emotion tags like <|NEUTRAL|>, <|HAPPY|>, etc.
                    text = out[0].get("text", str(out[0]))
                    label = _parse_sensevoice_output(text)
                    results[name] = {"label": label, "conf": 1.0, "probs": {}}
                else:
                    # emotion2vec models return labels and scores
                    first = out[0] if isinstance(out, list) else out
                    if isinstance(first, dict):
                        labels = first.get("labels", [])
                        scores = first.get("scores", [])
                        if labels and scores and len(labels) == len(scores):
                            best_idx = int(np.argmax(np.asarray(scores, dtype=float)))
                            results[name] = {
                                "label": str(labels[best_idx]),
                                "conf": float(scores[best_idx]),
                                "probs": {l: round(float(s), 4) for l, s in zip(labels, scores)},
                            }
                        else:
                            text = first.get("text", str(first))
                            results[name] = {"label": text, "conf": 1.0, "probs": {}}
                    else:
                        text = str(first)
                        results[name] = {"label": text, "conf": 1.0, "probs": {}}
            else:
                results[name] = {"label": "no result", "conf": 0, "probs": {}}
        except Exception as e:
            import traceback
            traceback.print_exc()
            results[name] = {"label": f"error: {e}", "conf": 0, "probs": {}}
    return results


def _parse_sensevoice_output(text: str) -> str:
    """Parse SenseVoice output text to extract emotion label."""
    text_lower = text.lower()
    if "<|happy|>" in text_lower or "happy" in text_lower:
        return "happy"
    if "<|sad|>" in text_lower or "sad" in text_lower:
        return "sad"
    if "<|angry|>" in text_lower or "angry" in text_lower:
        return "angry"
    if "<|neutral|>" in text_lower or "neutral" in text_lower:
        return "neutral"
    if "<|fear|>" in text_lower or "fear" in text_lower:
        return "fear"
    if "<|surprise|>" in text_lower or "surprise" in text_lower:
        return "surprise"
    if "<|disgust|>" in text_lower or "disgust" in text_lower:
        return "disgust"
    return text


# ============================================================
# HTML
# ============================================================

HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>多模态情绪识别实测</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:system-ui;background:#0f172a;color:#e2e8f0;display:flex;flex-direction:column;align-items:center;min-height:100vh;padding:20px}
h1{color:#38bdf8;margin-bottom:16px;font-size:1.4em}
.tabs{display:flex;gap:8px;margin-bottom:12px;flex-wrap:wrap;justify-content:center}
.tab{padding:8px 20px;background:#1e293b;border:1px solid #334155;border-radius:8px;cursor:pointer;color:#94a3b8;font-size:14px;transition:.2s}
.tab.active{background:#0f3460;color:#38bdf8;border-color:#38bdf8}
.main{display:flex;gap:16px;flex-wrap:wrap;justify-content:center}
.video-box video{width:640px;height:480px;border-radius:8px;border:2px solid #1e293b;background:#000}
canvas{display:none}
.results{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;max-width:900px}
.card{background:#1e293b;padding:16px;border-radius:8px;border:1px solid #334155;transition:all .3s}
.card.recommended{border-color:#f59e0b;background:#1e293b;box-shadow:0 0 12px rgba(245,158,11,0.3)}
.card-title{font-size:14px;font-weight:700;color:#38bdf8;margin-bottom:8px}
.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600;margin-left:6px}
.badge{background:#f59e0b;color:#0f172a}
.card-label{font-size:22px;font-weight:700;margin-bottom:8px}
.bar-row{display:flex;align-items:center;margin:3px 0}
.bar-name{width:60px;font-size:11px;color:#94a3b8}
.bar-track{flex:1;height:14px;background:#0f172a;border-radius:3px;overflow:hidden}
.bar-fill{height:100%;border-radius:3px;transition:width .2s}
.bar-val{width:44px;text-align:right;font-size:10px;color:#64748b;margin-left:4px}
.status{text-align:center;color:#475569;font-size:11px;margin-top:12px}
textarea{width:100%;height:60px;background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:8px;font-size:13px;resize:vertical}
.btn{padding:8px 20px;background:#0f3460;color:#38bdf8;border:1px solid #38bdf8;border-radius:6px;cursor:pointer;font-size:13px;margin:8px 4px}
.btn:hover{background:#1e40af}
.hidden{display:none}
input[type=file]{color:#94a3b8;font-size:12px}
</style></head><body>
<h1>多模态情绪识别实测</h1>
<div class="tabs">
  <div class="tab active" onclick="switchTab('face',this)">Face 面部</div>
  <div class="tab" onclick="switchTab('pose',this)">Pose 姿态</div>
  <div class="tab" onclick="switchTab('text',this)">Text 文本</div>
  <div class="tab" onclick="switchTab('audio',this)">Audio 语音</div>
</div>
<div class="main">
  <div>
    <div class="video-box" id="videoBox"><video id="v" autoplay playsinline muted></video><canvas id="c" width="640" height="480"></canvas></div>
    <div id="textBox" class="hidden" style="width:640px">
      <textarea id="txt" placeholder="输入中文文本..."></textarea>
      <button class="btn" onclick="sendText()">识别</button>
    </div>
    <div id="audioBox" class="hidden" style="width:640px">
      <div style="text-align:center;margin:16px 0">
        <button class="btn" id="recordBtn" onclick="toggleRecord()" style="font-size:18px;padding:12px 32px">🎤 开始录音</button>
        <div id="recordStatus" style="color:#94a3b8;font-size:12px;margin-top:8px">点击按钮开始录音</div>
      </div>
    </div>
  </div>
  <div class="results" id="results"></div>
</div>
<div class="status" id="st">连接中...</div>
<script>
let ws,currentTab='face',busy=false;
function switchTab(t,el){
  currentTab=t;document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));el.classList.add('active');
  document.getElementById('videoBox').classList.toggle('hidden',t==='text'||t==='audio');
  document.getElementById('textBox').classList.toggle('hidden',t!=='text');
  document.getElementById('audioBox').classList.toggle('hidden',t!=='audio');
  document.getElementById('results').innerHTML='';
  // If switching away from audio while recording, stop recording
  if(t!=='audio'&&recording&&mediaRecorder){
    mediaRecorder.stop();
    recording=false;
    document.getElementById('recordBtn').textContent='🎤 开始录音';
    document.getElementById('recordBtn').style.background='#0f3460';
    document.getElementById('recordStatus').textContent='点击按钮开始录音';
  }
  // Trigger new prediction for the current tab
  if(t==='face'||t==='pose'){
    // For face/pose, send current video frame
    setTimeout(()=>{busy=false;send();},100);
  }
}
let micStream=null;
async function cam(){
  const v=document.getElementById('v');
  // Try video+audio together first (triggers both permission dialogs)
  try{
    const stream=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480},audio:true});
    v.srcObject=stream;
    micStream=stream;
    console.log('Camera+Microphone OK');
  }catch(err1){
    console.log('Combined failed:', err1.message);
    // Fallback: video only
    try{
      const stream=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480},audio:false});
      v.srcObject=stream;
      console.log('Camera only (no microphone detected)');
    }catch(err2){
      console.error('Camera not available:', err2.message);
    }
  }
}
function send(){
  if(!ws||ws.readyState!==1||busy)return;
  if(currentTab==='text'||currentTab==='audio')return;
  const v=document.getElementById('v'),c=document.getElementById('c'),ctx=c.getContext('2d');
  ctx.drawImage(v,0,0,640,480);
  ws.send(JSON.stringify({image:c.toDataURL('image/jpeg',0.5),mode:currentTab}));
  busy=true;
}
function sendText(){
  if(!ws||ws.readyState!==1)return;
  const txt=document.getElementById('txt').value.trim();
  if(!txt)return;
  document.getElementById('results').innerHTML='<div class="card"><div class="card-title">识别中...</div></div>';
  ws.send(JSON.stringify({mode:'text',text:txt}));
}
// Audio recording
let mediaRecorder=null,audioChunks=[],recording=false,recStream=null;
async function toggleRecord(){
  if(!recording){
    try{
      // Reuse the mic stream from cam() or request new one
      let stream=micStream;
      if(!stream||stream.getAudioTracks().length===0){
        stream=await navigator.mediaDevices.getUserMedia({audio:true});
        micStream=stream;
      }
      // Clone tracks so stopping recording won't kill the mic stream
      const clonedTracks=stream.getAudioTracks().map(t=>t.clone());
      if(clonedTracks.length===0){
        document.getElementById('recordStatus').textContent='麦克风不可用';
        return;
      }
      recStream=new MediaStream(clonedTracks);
      mediaRecorder=new MediaRecorder(recStream);
      audioChunks=[];
      mediaRecorder.ondataavailable=e=>{if(e.data.size>0)audioChunks.push(e.data);};
      mediaRecorder.onstop=async()=>{
        // Stop cloned tracks only - micStream tracks remain alive
        recStream.getTracks().forEach(t=>t.stop());
        recStream=null;
        const blob=new Blob(audioChunks,{type:'audio/webm'});
        const reader=new FileReader();
        reader.onload=()=>{
          if(!ws||ws.readyState!==1){
            document.getElementById('recordStatus').textContent='连接已断开，请重试';
            return;
          }
          document.getElementById('results').innerHTML='<div class="card"><div class="card-title">识别中...</div></div>';
          ws.send(JSON.stringify({mode:'audio',audio:reader.result}));
        };
        reader.readAsDataURL(blob);
      };
      mediaRecorder.start();
      recording=true;
      document.getElementById('recordBtn').textContent='⏹ 停止录音';
      document.getElementById('recordBtn').style.background='#c0392b';
      document.getElementById('recordStatus').textContent='录音中...';
    }catch(e){
      document.getElementById('recordStatus').textContent='麦克风权限被拒绝';
    }
  }else{
    mediaRecorder.stop();
    recording=false;
    document.getElementById('recordBtn').textContent='🎤 开始录音';
    document.getElementById('recordBtn').style.background='#0f3460';
    document.getElementById('recordStatus').textContent='识别中...';
  }
}
// 推荐模型列表
const RECOMMENDED_MODELS = {
  'mo_thecreator_vit': '⭐ 推荐',
  'trpakov_vit': '备选',
  'Chinese-Emotion': '⭐ 推荐',
  'Erlangshen-110M': '备选',
  'emotion2vec_plus_large': '⭐ 推荐',
  'emotion2vec_plus_base': '备选',
  'agcn': '⭐ 推荐',
  'ctrgcn': '备选',
};

function showResults(d){
  // Check if the results match the current tab
  // If not, ignore them (stale response from previous tab)
  if(d.mode && d.mode !== currentTab)return;

  const r=document.getElementById('results');r.innerHTML='';
  // Reset audio status if in audio tab
  if(currentTab==='audio'){
    const rs=document.getElementById('recordStatus');
    if(rs)rs.textContent='点击按钮开始录音';
  }
  if(!d.results)return;
  Object.entries(d.results).forEach(([name,data])=>{
    const card=document.createElement('div');
    const isRecommended=RECOMMENDED_MODELS[name];
    card.className='card' + (isRecommended && isRecommended.includes('推荐') ? ' recommended' : '');
    const badge=isRecommended ? `<span class="badge">${isRecommended}</span>` : '';
    card.innerHTML=`<div class="card-title">${name} ${badge}</div><div class="card-label">${data.label} (${data.conf.toFixed(3)})</div>`;
    if(data.probs&&Object.keys(data.probs).length>0){
      Object.entries(data.probs).sort((a,b)=>b[1]-a[1]).forEach(([n,v])=>{
        const p=(v*100).toFixed(1),c=v>.3?'#38bdf8':v>.1?'#1e40af':'#1e293d';
        card.innerHTML+=`<div class="bar-row"><span class="bar-name">${n}</span><div class="bar-track"><div class="bar-fill" style="width:${p}%;background:${c}"></div></div><span class="bar-val">${v.toFixed(3)}</span></div>`;
      });
    }
    r.appendChild(card);
  });
}
function connect(){
  // Close existing connection if any
  if(ws){
    try{ws.close();}catch(e){}
    ws=null;
  }
  ws=new WebSocket(`wss://${location.hostname}:WS_PORT`);
  ws.onopen=()=>{document.getElementById('st').textContent='已连接';send()};
  ws.onclose=()=>{document.getElementById('st').textContent='断开，重连中...';setTimeout(connect,2000)};
  ws.onmessage=e=>{
    try{showResults(JSON.parse(e.data));}catch(err){}
    busy=false;send();
  };
}
cam();connect();
</script></body></html>"""


# ============================================================
# WebSocket handler
# ============================================================

async def ws_handler(websocket):
    async for msg in websocket:
        try:
            data = json.loads(msg)
            mode = data.get("mode", "face")

            if mode == "face":
                img_b64 = data.get("image", "")
                if not img_b64 or "," not in img_b64:
                    results = {"error": {"label": "invalid image format", "conf": 0, "probs": {}}}
                else:
                    img_b64 = img_b64.split(",", 1)[1]
                    frame = cv2.imdecode(np.frombuffer(base64.b64decode(img_b64), np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        results = {"error": {"label": "decode failed", "conf": 0, "probs": {}}}
                    else:
                        results = predict_face_all(frame)

            elif mode == "pose":
                img_b64 = data.get("image", "")
                if not img_b64 or "," not in img_b64:
                    results = {"error": {"label": "invalid image format", "conf": 0, "probs": {}}}
                else:
                    img_b64 = img_b64.split(",", 1)[1]
                    frame = cv2.imdecode(np.frombuffer(base64.b64decode(img_b64), np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        results = {"error": {"label": "decode failed", "conf": 0, "probs": {}}}
                    else:
                        results = predict_pose_all(frame)

            elif mode == "text":
                text = data.get("text", "").strip()
                if not text:
                    results = {"error": {"label": "empty text", "conf": 0, "probs": {}}}
                else:
                    results = predict_text_all(text)

            elif mode == "audio":
                audio_b64 = data.get("audio", "")
                if not audio_b64 or "," not in audio_b64:
                    results = {"error": {"label": "invalid audio format", "conf": 0, "probs": {}}}
                else:
                    audio_b64 = audio_b64.split(",", 1)[1]
                    audio_bytes = base64.b64decode(audio_b64)
                    import tempfile
                    tmp_path = None
                    results = {}  # Initialize results before try block
                    try:
                        # Use .webm suffix to match MediaRecorder output format
                        tmp = tempfile.NamedTemporaryFile(suffix=".webm", delete=False)
                        tmp_path = tmp.name
                        tmp.write(audio_bytes)
                        tmp.close()
                        results = predict_audio_all(tmp_path)
                    except Exception as e:
                        results = {"error": {"label": f"audio processing failed: {e}", "conf": 0, "probs": {}}}
                    finally:
                        # Ensure temp file is cleaned up
                        if tmp_path:
                            Path(tmp_path).unlink(missing_ok=True)

            else:
                results = {}

            await websocket.send(json.dumps({"mode": mode, "results": results}))

        except Exception as e:
            import traceback
            traceback.print_exc()
            await websocket.send(json.dumps({"results": {"error": {"label": str(e), "conf": 0, "probs": {}}}}))


# ============================================================
# Main
# ============================================================

def get_local_ip():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except:
        return "localhost"
    finally:
        s.close()


def main():
    local_ip = get_local_ip()
    ws_port = 8765
    https_port = 8766

    cert_dir = Path(__file__).resolve().parent
    cert_file = str(cert_dir / "cert.pem")
    key_file = str(cert_dir / "cert.key")

    # Generate self-signed cert if not exists
    if not Path(cert_file).exists() or not Path(key_file).exists():
        print("[CERT] Generating self-signed certificate...")
        try:
            from cryptography import x509
            from cryptography.x509.oid import NameOID
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import rsa
            import datetime

            # Generate key
            key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

            # Create cert with SAN including local IP
            subject = issuer = x509.Name([
                x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Depression System"),
            ])

            # Build SAN list with localhost, 127.0.0.1, and local IP
            san_list = [
                x509.DNSName("localhost"),
                x509.DNSName("127.0.0.1"),
                x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
            ]
            # Add local IP address
            if local_ip and local_ip != "localhost":
                san_list.append(x509.IPAddress(ipaddress.IPv4Address(local_ip)))
                san_list.append(x509.DNSName(local_ip))

            cert = (
                x509.CertificateBuilder()
                .subject_name(subject)
                .issuer_name(issuer)
                .public_key(key.public_key())
                .serial_number(x509.random_serial_number())
                .not_valid_before(datetime.datetime.utcnow())
                .not_valid_after(datetime.datetime.utcnow() + datetime.timedelta(days=365))
                .add_extension(
                    x509.SubjectAlternativeName(san_list),
                    critical=False,
                )
                .sign(key, hashes.SHA256())
            )

            # Write key
            with open(key_file, "wb") as f:
                f.write(key.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.TraditionalOpenSSL,
                    encryption_algorithm=serialization.NoEncryption(),
                ))

            # Write cert
            with open(cert_file, "wb") as f:
                f.write(cert.public_bytes(serialization.Encoding.PEM))

            print("[CERT] Certificate generated successfully!")
        except ImportError:
            print("[CERT] cryptography not installed, trying openssl...")
            import subprocess
            subprocess.run([
                "openssl", "req", "-x509", "-newkey", "rsa:2048",
                "-keyout", key_file, "-out", cert_file,
                "-days", "365", "-nodes",
                "-subj", "/CN=localhost/O=Depression System"
            ], check=True)
            print("[CERT] Certificate generated with openssl!")
        except Exception as e:
            print(f"[CERT] Failed to generate certificate: {e}")
            print("[CERT] Please install cryptography: pip install cryptography")
            return

    # Load all models
    print("\n" + "=" * 50)
    print("  Loading models...")
    print("=" * 50)

    face_count = load_all_face_models()
    pose_count = load_all_pose_models()
    text_count = load_all_text_models()
    audio_count = load_all_audio_models()

    # Print summary
    print("\n" + "=" * 50)
    print("  MODEL STATUS SUMMARY")
    print("=" * 50)
    print(f"  Face:  {face_count} models loaded")
    print(f"  Pose:  {pose_count} models loaded")
    print(f"  Text:  {text_count} models loaded")
    print(f"  Audio: {audio_count} models loaded")
    print("=" * 50)

    total = face_count + pose_count + text_count + audio_count
    if total == 0:
        print("  ⚠️  No models loaded! Check errors above.")
    else:
        print(f"  ✅ {total} models ready")
    print("=" * 50 + "\n")

    # HTML - replace placeholder port with actual port
    html = HTML.replace("WS_PORT", str(ws_port))

    # HTTPS server
    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode())
        def log_message(self, *a):
            pass

    httpd = HTTPServer(("0.0.0.0", https_port), Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert_file, key_file)
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    print(f"  本机访问:   https://localhost:{https_port}")
    print(f"  局域网访问: https://{local_ip}:{https_port}")
    print("=" * 50)
    print("  使麦克风正常工作的步骤：")
    print("  1. Chrome 地址栏输入: chrome://flags/#allow-insecure-localhost")
    print("  2. 将 'Allow invalid certificates for resources loaded from localhost' 设为 Enabled")
    print("  3. 重启 Chrome")
    print("  4. 访问 https://localhost:8766，点击'高级'→'继续访问'")
    print("  5. 点击地址栏锁图标，将麦克风设为'允许'")
    print("=" * 50)

    # WSS server
    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.load_cert_chain(cert_file, key_file)

    stop_event = asyncio.Event()

    def signal_handler():
        stop_event.set()

    async def serve_ws():
        # Handle Ctrl+C gracefully
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, signal_handler)
            except NotImplementedError:
                pass  # Windows doesn't support add_signal_handler

        async with websockets.serve(ws_handler, "0.0.0.0", ws_port, ssl=ssl_ctx):
            await stop_event.wait()
            print("\n[SERVER] Shutting down...")

    # Cleanup function for temporary directories and resources
    def cleanup_temp_dirs():
        import shutil
        # Clean up face model temp dirs
        for tmp_dir in _face_tmp_dirs:
            try:
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            except Exception:
                pass
        # Clean up MediaPipe Pose instance
        global _mp_pose
        if _mp_pose is not None:
            try:
                _mp_pose.close()
                _mp_pose = None
            except Exception:
                pass

    # Register cleanup on exit
    import atexit
    atexit.register(cleanup_temp_dirs)

    try:
        asyncio.run(serve_ws())
    finally:
        cleanup_temp_dirs()


if __name__ == "__main__":
    main()
