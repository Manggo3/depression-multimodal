"""多模态情绪识别模型评测平台（全模型同时评测版）

Usage:
    conda activate lq_fptan
    pip install websockets cryptography
    python scripts/multimodal_eval_app.py
    python scripts/multimodal_eval_app.py --pose-min-frames 32  # 调整姿态识别最少帧数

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
import socket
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Model size tracking
# ============================================================

_model_sizes = {}  # {model_name: disk_size_mb}
_model_memory = {}  # {model_name: loaded_memory_mb}


def get_process_memory_mb():
    """Get current process working set size in MB (Windows)."""
    import ctypes
    import ctypes.wintypes as wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.windll.kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    )
    return round(counters.WorkingSetSize / 1024 / 1024, 1)


def get_dir_size_mb(path):
    """Calculate total size of a directory or file in MB."""
    p = Path(path)
    if p.is_file():
        return round(p.stat().st_size / 1024 / 1024, 1)
    total = 0
    for f in p.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return round(total / 1024 / 1024, 1)


def _measure_load(model_name, disk_path=None):
    """Return a context manager that measures memory delta and records it."""
    class _MemTracker:
        def __enter__(self):
            self.mem_before = get_process_memory_mb()
            return self
        def __exit__(self, *exc):
            mem_after = get_process_memory_mb()
            delta = round(mem_after - self.mem_before, 1)
            # Always record, even if delta <= 0 (measurement noise)
            _model_memory[model_name] = max(delta, 0)
            if disk_path:
                _model_sizes[model_name] = get_dir_size_mb(disk_path)
    return _MemTracker()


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
    try:
        import onnxruntime as ort

        with _measure_load("onnx_fer_resnet18", PROJECT_ROOT / "src" / "face" / "fer_resnet18.onnx"):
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
    except (ImportError, Exception):
        pass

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
        with _measure_load("hsemotion_b0", Path.home() / ".hsemotion" / "enet_b0_8_best_afew.pt"):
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
            with _measure_load("hsemotion_b2", Path.home() / ".hsemotion" / "enet_b2_8.pt"):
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
        with _measure_load("deepface_emotion", Path.home() / ".deepface" / "weights" / "facial_expression_model_weights.h5"):
            pass  # DeepFace loads model lazily on first use
        _face_models["deepface_emotion"] = {
            "DeepFace": DeepFace,
            "detector": detector,
        }
    except (ImportError, Exception):
        pass  # Silently skip if not available

    # FER Default
    try:
        from fer import FER
        import fer as fer_pkg
        fer_data_dir = Path(fer_pkg.__file__).parent / "data"
        with _measure_load("fer_default", fer_data_dir / "emotion_model_quantized.tflite"):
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
        _hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
        with _measure_load("mo_thecreator_vit", _hf_cache / "models--mo-thecreator--vit-Facial-Expression-Recognition"):
            pipe = hf_pipeline("image-classification", model="mo-thecreator/vit-Facial-Expression-Recognition")
        _face_models["mo_thecreator_vit"] = {
            "detector": detector,
            "pipeline": pipe,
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
        with _measure_load("trpakov_vit", _hf_cache / "models--trpakov--vit-face-expression"):
            pipe = hf_pipeline("image-classification", model="trpakov/vit-face-expression")
        _face_models["trpakov_vit"] = {
            "detector": detector,
            "pipeline": pipe,
            "labels_map": {
                "angry": "angry", "disgust": "disgust", "fear": "fear",
                "happy": "happy", "sad": "sad", "surprise": "surprise", "neutral": "neutral",
            },
        }
    except Exception:
        pass  # Silently skip if not available

    # abhilash88 (评测模型)
    try:
        from transformers import pipeline as hf_pipeline
        with _measure_load("abhilash88", _hf_cache / "models--abhilash88--face-emotion-detection"):
            pipe = hf_pipeline("image-classification", model="abhilash88/face-emotion-detection")
        _face_models["abhilash88"] = {
            "detector": detector,
            "pipeline": pipe,
            "labels_map": {
                "LABEL_0": "angry", "LABEL_1": "disgust", "LABEL_2": "fear",
                "LABEL_3": "happy", "LABEL_4": "sad", "LABEL_5": "surprise", "LABEL_6": "neutral",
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

    # abhilash88
    m = _face_models.get("abhilash88")
    if m:
        try:
            from PIL import Image
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            result = m["pipeline"](pil_img)
            if isinstance(result, list) and result:
                pred = result[0]
                label_raw = pred.get("label", "unknown")
                label = m["labels_map"].get(label_raw, label_raw)
                conf = float(pred.get("score", 0))
                all_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
                probs = {}
                for r in result:
                    l = m["labels_map"].get(r["label"], r["label"])
                    probs[l] = round(float(r.get("score", 0)), 4)
                results["abhilash88"] = {
                    "label": label,
                    "conf": conf,
                    "probs": probs,
                }
        except Exception as e:
            results["abhilash88"] = {"label": "error", "conf": 0, "probs": {}}

    return results


# ============================================================
# Pose models
# ============================================================

_pose_models = {}
_pose_buffer = []
_mp_pose = None  # Reuse MediaPipe Pose instance
_pose_last_results = {}  # 上次识别结果（所有模型）
_pose_last_time = 0  # 上次识别时间
_pose_state_machines = {}  # 每个模型的状态机 {model_name: {current_state, candidate_state, candidate_count}}
_pose_traditional_classifier = None
_pose_simple_predict_fn = None
POSE_MIN_FRAMES = 64   # 至少累积多少帧才开始识别（2秒@30fps）
POSE_USE_FRAMES = 64   # 送入模型的帧数（与上半身模型训练一致，seq_len=64）
POSE_STATIC_THRESH = 1e-3  # 关键点帧间方差低于此值视为静止（提高阈值，更容易触发）
POSE_LABEL_MAP = {"ang": "angry", "sad": "sad", "neu": "neutral", "hap": "happy"}
POSE_NEUTRAL_THRESH = 0.25  # neutral 优先级阈值：neutral 概率 >= 此值时输出 neutral
POSE_INTERVAL_SEC = 0.5    # 识别间隔（秒），不是每帧都识别
POSE_CONFIRM_COUNT = 3     # 需要连续 N 次确认才切换状态
POSE_USE_MODEL = "ctrgcn"  # 只用最好的模型，可选: ctrgcn, agcn, stgcn, bilstm, simple
POSE_USE_SIMPLE = False    # 是否使用简单规则分类器（优先级高于 POSE_USE_MODEL）
POSE_STATIC_NEUTRAL_ENABLED = False
POSE_CLASSIC_MODEL_PATH = ""
POSE_CLASSIC_METADATA_PATH = ""
POSE_SIMPLE_DEFAULT_MIN_FRAMES = 16
POSE_SIMPLE_DEFAULT_USE_FRAMES = 32
POSE_SIMPLE_DEFAULT_INTERVAL_SEC = 0.2
POSE_SIMPLE_DEFAULT_CONFIRM_COUNT = 1

# 上半身关键点索引（MediaPipe 33 点的前 23 个）
UPPER_BODY_INDICES = list(range(0, 23))  # 0-22: 头部 + 上半身


def _normalize_pose_seq(seq: np.ndarray, num_joints: int = 23) -> np.ndarray:
    """归一化骨骼序列。

    对于上半身模型（23 关键点）：以肩部中点为原点
    对于全身模型（33 关键点）：以髋部中点为原点

    输入 shape: (T, V, C)  其中 C=4 → [x, y, z, visibility]
    输出 shape: (T, V, C)
    """
    xyz = seq[:, :, :3].astype(np.float32)
    vis = seq[:, :, 3:4].astype(np.float32)

    if num_joints <= 23:
        # 上半身模型：以肩部中点为原点（MediaPipe joint 11/12）
        root = (xyz[:, 11:12, :] + xyz[:, 12:13, :]) * 0.5
    else:
        # 全身模型：以髋部中点为原点（MediaPipe joint 23/24）
        root = (xyz[:, 23:24, :] + xyz[:, 24:25, :]) * 0.5

    xyz = xyz - root
    # 按每帧平均骨长归一化
    scale = np.linalg.norm(xyz, axis=2, keepdims=False).mean(axis=1, keepdims=True)
    scale = np.maximum(scale, 1e-4).reshape(-1, 1, 1)
    xyz = xyz / scale
    return np.concatenate([xyz, vis], axis=2)


def _pose_sentiment_group(label: str) -> str:
    """Map simple pose labels to coarse sentiment groups for downstream fusion."""
    label = (label or "").strip().lower()
    if label in {"negative", "angry", "sad"}:
        return "negative"
    if label in {"positive", "happy"}:
        return "positive"
    return "neutral"


def load_simple_pose_backend():
    """Load the simple pose backend and optional traditional model."""
    global _pose_traditional_classifier, _pose_simple_predict_fn

    try:
        from src.pose.simple_pose_classifier import (
            TraditionalPoseClassifier,
            predict_with_neutral_priority,
        )
    except Exception:
        return False

    _pose_simple_predict_fn = predict_with_neutral_priority
    _pose_traditional_classifier = None

    candidate_pairs = []
    if POSE_CLASSIC_MODEL_PATH:
        metadata_path = Path(POSE_CLASSIC_METADATA_PATH) if POSE_CLASSIC_METADATA_PATH else None
        candidate_pairs.append((Path(POSE_CLASSIC_MODEL_PATH), metadata_path))

    candidate_pairs.extend([
        (
            PROJECT_ROOT / "experiments" / "pose" / "classic" / "best_model.joblib",
            PROJECT_ROOT / "experiments" / "pose" / "classic" / "best_model_meta.joblib",
        ),
        (
            PROJECT_ROOT / "experiments" / "pose" / "classic" / "model.joblib",
            PROJECT_ROOT / "experiments" / "pose" / "classic" / "metadata.joblib",
        ),
        (
            PROJECT_ROOT / "experiments" / "pose" / "classic" / "best_model.pkl",
            PROJECT_ROOT / "experiments" / "pose" / "classic" / "best_model_meta.pkl",
        ),
        (
            PROJECT_ROOT / "experiments" / "pose" / "classic" / "model.pkl",
            PROJECT_ROOT / "experiments" / "pose" / "classic" / "metadata.pkl",
        ),
    ])

    for model_path, metadata_path in candidate_pairs:
        if not model_path.exists():
            continue
        meta_arg = str(metadata_path) if metadata_path and metadata_path.exists() else None
        try:
            with _measure_load("simple", model_path):
                _pose_traditional_classifier = TraditionalPoseClassifier.load(
                    model_path=str(model_path),
                    metadata_path=meta_arg,
                )
            break
        except Exception:
            _pose_traditional_classifier = None

    return True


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
        # 使用上半身 23 关键点模型（seq_len=64）
        ckpt_dir = PROJECT_ROOT / "experiments" / "pose" / "emotiontalk" / "upper_body"
        ckpt_map = {
            "stgcn": "stgcn_seq64/best_model.pt",
            "bilstm": "bilstm_seq64/best_model.pt",
            "agcn": "agcn_seq64/best_model.pt",
            "ctrgcn": "ctrgcn_seq64/best_model.pt",
        }
        # 如果上半身模型不存在，回退到全身模型
        fallback_dir = PROJECT_ROOT / "experiments" / "pose" / "emotiontalk"
        fallback_map = {
            "stgcn": "stgcn/best_model.pt",
            "bilstm": "bilstm/best_model.pt",
            "agcn": "agcn/best_model.pt",
            "ctrgcn": "ctrgcn/best_model.pt",
        }

        for name, rel in ckpt_map.items():
            p = ckpt_dir / rel
            # 如果上半身模型不存在，尝试全身模型
            if not p.exists():
                p = fallback_dir / fallback_map.get(name, "")
                if not p.exists():
                    continue  # Silently skip if not found

            try:
                with _measure_load(name, p):
                    ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
                    if "model_state" in ckpt:
                        sd = ckpt["model_state"]
                    elif "state_dict" in ckpt:
                        sd = ckpt["state_dict"]
                    else:
                        sd = ckpt
                    l2i = ckpt.get("label2id", {"ang": 0, "sad": 1, "neu": 2, "hap": 3})
                    i2l = {v: k for k, v in l2i.items()}
                    # 对于 bilstm，从 input_dim 计算 num_joints
                    if name == "bilstm" and "num_joints" not in ckpt:
                        input_dim = ckpt.get("input_dim", 92)
                        in_channels = ckpt.get("in_channels", 4)
                        num_joints = input_dim // in_channels
                    else:
                        num_joints = ckpt.get("num_joints", 23)  # 默认 23（上半身）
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


def _apply_state_machine(model_name, predicted_label, conf):
    """状态机平滑：需要连续 N 次确认才切换状态。每个模型独立维护状态。"""
    global _pose_state_machines

    # 初始化模型的状态机
    if model_name not in _pose_state_machines:
        _pose_state_machines[model_name] = {
            "current_state": "neutral",
            "candidate_state": None,
            "candidate_count": 0
        }

    sm = _pose_state_machines[model_name]

    if predicted_label == sm["current_state"]:
        # 与当前状态一致，重置候选
        sm["candidate_state"] = None
        sm["candidate_count"] = 0
        return sm["current_state"]

    if predicted_label == sm["candidate_state"]:
        # 与候选状态一致，计数+1
        sm["candidate_count"] += 1
        if sm["candidate_count"] >= POSE_CONFIRM_COUNT:
            # 连续确认，切换状态
            sm["current_state"] = sm["candidate_state"]
            sm["candidate_state"] = None
            sm["candidate_count"] = 0
    else:
        # 新的候选状态
        sm["candidate_state"] = predicted_label
        sm["candidate_count"] = 1

    return sm["current_state"]  # 返回当前状态，不切换


def predict_pose_all(frame):
    """Run all pose models on frame, return {model: {label, conf, probs}}.

    评测方案：
    1. 运行所有 4 个模型
    2. 每个模型独立应用 neutral 优先级和状态机
    3. 识别间隔 0.5 秒（不是每帧）
    """
    global _pose_buffer, _mp_pose, _pose_last_results, _pose_last_time
    import torch
    import mediapipe as mp
    import time

    # --- 控制识别频率：每 0.5 秒识别一次 ---
    current_time = time.time()
    if current_time - _pose_last_time < POSE_INTERVAL_SEC:
        # 未到识别间隔，返回上次结果
        return _pose_last_results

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

    if len(_pose_buffer) < POSE_MIN_FRAMES:
        return {}

    # Ensure consistent sequence length for all models
    seq_full = np.stack(_pose_buffer[-POSE_USE_FRAMES:])  # (T, 33, C)

    # --- 提取上半身关键点（23 个）---
    seq_upper = seq_full[:, UPPER_BODY_INDICES, :]  # (T, 23, C)

    # --- 静止检测：用上半身关键点计算方差 ---
    xy_var = seq_upper[:, :, :2].reshape(seq_upper.shape[0], -1).var(axis=0).mean()
    if POSE_STATIC_NEUTRAL_ENABLED and xy_var < POSE_STATIC_THRESH:
        neutral_probs = {"angry": 0.0, "sad": 0.0, "neutral": 1.0, "happy": 0.0}
        neutral_result = {"label": "neutral", "conf": 1.0, "probs": neutral_probs}
        if POSE_USE_SIMPLE:
            _pose_last_results = {"simple": neutral_result}
        else:
            _pose_last_results = {name: neutral_result for name in _pose_models}
        _pose_last_time = current_time
        return _pose_last_results

    # --- 归一化：用上半身关键点 ---
    seq = _normalize_pose_seq(seq_upper, num_joints=23)

    # --- 使用简单/传统分类器 ---
    if POSE_USE_SIMPLE:
        try:
            if _pose_simple_predict_fn is None:
                raise RuntimeError("simple pose backend unavailable")
            result = _pose_simple_predict_fn(
                seq_upper,
                neutral_thresh=POSE_NEUTRAL_THRESH,
                num_classes=3,
                classifier=_pose_traditional_classifier,
            )
            sentiment_group = _pose_sentiment_group(result["label"])
            simple_result = {
                "label": result["label"],
                "conf": result["conf"],
                "probs": result["probs"],
                "sentiment_group": sentiment_group,
            }
            # 应用状态机
            smoothed_label = _apply_state_machine("simple", result["label"], result["conf"])
            simple_result["label"] = smoothed_label
            simple_result["sentiment_group"] = _pose_sentiment_group(smoothed_label)
            _pose_last_results = {"simple": simple_result}
            _pose_last_time = current_time
            return _pose_last_results
        except Exception as e:
            print(f"[POSE] Simple classifier error: {e}")
            import traceback
            traceback.print_exc()

    # --- 检查深度模型是否可用 ---
    if not _pose_models:
        return {}

    results = {}

    # --- 运行所有模型 ---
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

                # Neutral 优先级调整（静止坐姿场景）：
                # 策略：如果 neutral 概率 >= 阈值，直接输出 neutral
                # 否则输出最大概率的类别
                neutral_idx = None
                for idx_tmp, label_tmp in i2l.items():
                    if label_tmp == "neu":
                        neutral_idx = idx_tmp
                        break

                # 先取最大概率
                idx = int(np.argmax(pa))
                raw_label = i2l.get(idx, str(idx))
                label = POSE_LABEL_MAP.get(raw_label, raw_label)
                conf = float(pa[idx])

                # Neutral 优先级：如果 neutral 概率 >= 阈值，输出 neutral
                if neutral_idx is not None:
                    neutral_prob = float(pa[neutral_idx])
                    if neutral_prob >= POSE_NEUTRAL_THRESH:
                        idx = neutral_idx
                        raw_label = "neu"
                        label = "neutral"
                        conf = neutral_prob

                probs = {POSE_LABEL_MAP.get(i2l.get(i, str(i)), i2l.get(i, str(i))): round(float(p), 4) for i, p in enumerate(pa)}

                # --- 状态机平滑：连续 N 次确认才切换 ---
                smoothed_label = _apply_state_machine(name, label, conf)
                results[name] = {"label": smoothed_label, "conf": conf, "probs": probs}

        except Exception as e:
            import traceback
            print(f"[POSE] {name} error: {e}")
            traceback.print_exc()
            results[name] = {"label": "error", "conf": 0, "probs": {}}

    _pose_last_results = results
    _pose_last_time = current_time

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
        "Erlangshen-330M": "IDEA-CCNL/Erlangshen-Roberta-330M-Sentiment",
        "WJL110": "WJL110/emotion-classifier",
        "UER-JD-Binary": "uer/roberta-base-finetuned-jd-binary-chinese",
        "UER-Dianping": "uer/roberta-base-finetuned-dianping-chinese",
        "UER-JD-Full": "uer/roberta-base-finetuned-jd-full-chinese",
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
            with _measure_load(name, cache_dir):
                _text_pipelines[name] = pipeline(
                    "text-classification",
                    model=model_id,
                    top_k=None,
                    function_to_apply="sigmoid"
                )
        except TypeError:
            # Fallback for older transformers versions
            try:
                with _measure_load(name, cache_dir):
                    _text_pipelines[name] = pipeline(
                        "text-classification",
                        model=model_id,
                    return_all_scores=True
                )
                _model_sizes[name] = get_dir_size_mb(cache_dir)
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

# UER JD Binary label mapping
_UER_JD_BINARY_LABELS = {
    "negative (stars 1, 2 and 3)": "消极",
    "positive (stars 4 and 5)": "积极",
}

# UER Dianping label mapping
_UER_DIANPING_LABELS = {
    "negative (stars 1, 2 and 3)": "消极",
    "positive (stars 4 and 5)": "积极",
}

# UER JD Full label mapping
_UER_JD_FULL_LABELS = {
    "star 1": "很差",
    "star 2": "较差",
    "star 3": "中等",
    "star 4": "较好",
    "star 5": "很好",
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
            elif name in ("Erlangshen-110M", "Erlangshen-330M"):
                label_map = _ERLANGSHEN_LABELS
            elif name == "WJL110":
                label_map = _WJL110_LABELS
            elif name == "UER-JD-Binary":
                label_map = _UER_JD_BINARY_LABELS
            elif name == "UER-Dianping":
                label_map = _UER_DIANPING_LABELS
            elif name == "UER-JD-Full":
                label_map = _UER_JD_FULL_LABELS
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
                    with _measure_load(name, model_dir):
                        _audio_models[name] = AutoModel(model=f"iic/{name}", trust_remote_code=True, disable_update=True)
            except Exception:
                pass  # Silently skip

        # SenseVoice Small
        try:
            model_dir = Path(os.path.expanduser("~/.cache/modelscope/hub/models/iic/SenseVoiceSmall"))
            if model_dir.exists():
                with _measure_load("sensevoice_small", model_dir):
                    _audio_models["sensevoice_small"] = AutoModel(
                        model="iic/SenseVoiceSmall",
                        trust_remote_code=True,
                        disable_update=True
                    )
        except Exception:
            pass  # Silently skip
    except (ImportError, Exception):
        pass  # Silently skip

    # superb_wav2vec2_er (transformers pipeline)
    try:
        from transformers import pipeline as hf_pipeline
        cache_dir = Path(os.path.expanduser("~/.cache/huggingface/hub/models--superb--wav2vec2-base-superb-er"))
        if cache_dir.exists():
            with _measure_load("superb_wav2vec2_er", cache_dir):
                _audio_models["superb_wav2vec2_er"] = hf_pipeline("audio-classification", model="superb/wav2vec2-base-superb-er")
    except Exception:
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
            # superb_wav2vec2_er uses transformers pipeline
            if name == "superb_wav2vec2_er":
                _WAV2VEC_LABEL_MAP = {"neu": "neutral", "hap": "happy", "ang": "angry", "sad": "sad"}
                out = model(audio_path)
                if out and len(out) > 0:
                    best = max(out, key=lambda x: x.get("score", 0))
                    results[name] = {
                        "label": _WAV2VEC_LABEL_MAP.get(best["label"], best["label"]),
                        "conf": float(best["score"]),
                        "probs": {_WAV2VEC_LABEL_MAP.get(r["label"], r["label"]): round(float(r["score"]), 4) for r in out},
                    }
                else:
                    results[name] = {"label": "no result", "conf": 0, "probs": {}}
                continue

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
                            # Extract English part from "生气/angry" format
                            clean_labels = [l.split("/")[-1].strip() if "/" in str(l) else str(l) for l in labels]
                            best_idx = int(np.argmax(np.asarray(scores, dtype=float)))
                            results[name] = {
                                "label": clean_labels[best_idx],
                                "conf": float(scores[best_idx]),
                                "probs": {l: round(float(s), 4) for l, s in zip(clean_labels, scores)},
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
.video-box{position:relative}
.video-box video{width:640px;height:480px;border-radius:8px;border:2px solid #1e293b;background:#000}
.video-box .cam-status{position:absolute;top:8px;left:8px;padding:4px 10px;border-radius:4px;font-size:11px;font-weight:600;z-index:10}
.cam-ok{background:#065f46;color:#6ee7b7}
.cam-err{background:#7f1d1d;color:#fca5a5}
canvas{display:none}
.results{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;max-width:900px}
.results-group{margin-bottom:16px}
.group-title{font-size:13px;font-weight:700;color:#64748b;margin-bottom:8px;padding-left:4px;border-left:3px solid #334155;padding-left:8px}
.card{background:#1e293b;padding:16px;border-radius:8px;border:1px solid #334155;transition:all .3s}
.card.recommended{border-color:#f59e0b;background:#1e293b;box-shadow:0 0 12px rgba(245,158,11,0.3)}
.card-title{font-size:14px;font-weight:700;color:#38bdf8;margin-bottom:4px;display:flex;align-items:center;flex-wrap:wrap;gap:4px}
.model-info{margin-bottom:8px;display:flex;align-items:center;gap:6px}
.model-desc{font-size:11px;color:#64748b}
.model-url{font-size:10px;color:#38bdf8;text-decoration:none;padding:1px 6px;border:1px solid #334155;border-radius:3px}
.model-url:hover{background:#1e293b;border-color:#38bdf8}
.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600;background:#f59e0b;color:#0f172a}
.badge-eval{background:#64748b;color:#f1f5f9}
.size-tag{display:inline-block;padding:2px 6px;border-radius:4px;font-size:10px;font-weight:500;background:#1e293b;color:#94a3b8;border:1px solid #334155}
.size-tag.mem{background:#1e3a5f;color:#7dd3fc;border-color:#1e4a7f}
.time-tag{display:inline-block;padding:2px 6px;border-radius:4px;font-size:10px;font-weight:500;background:#1a2e1a;color:#86efac;border:1px solid #2d4a2d}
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
.loading{text-align:center;padding:32px;color:#38bdf8}
.loading::after{content:'';display:inline-block;width:20px;height:20px;border:2px solid #334155;border-top-color:#38bdf8;border-radius:50%;animation:spin .6s linear infinite;margin-left:8px;vertical-align:middle}
@keyframes spin{to{transform:rotate(360deg)}}
input[type=file]{color:#94a3b8;font-size:12px}
/* Emotion colors */
.emo-angry{color:#ef4444}.emo-happy{color:#fbbf24}.emo-sad{color:#60a5fa}
.emo-neutral{color:#94a3b8}.emo-surprise{color:#c084fc}.emo-fear{color:#f97316}
.emo-disgust{color:#84cc16}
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
    <div class="video-box" id="videoBox">
      <div class="cam-status cam-err" id="camStatus">摄像头未开启</div>
      <video id="v" autoplay playsinline muted></video><canvas id="c" width="640" height="480"></canvas>
    </div>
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
let ws,currentTab='face',busy=false,busyTimer=null;
const POSE_MIN_FRAMES=WS_POSE_MIN_FRAMES;
const EMO_COLORS={angry:'#ef4444',happy:'#fbbf24',sad:'#60a5fa',neutral:'#94a3b8',surprise:'#c084fc',fear:'#f97316',disgust:'#84cc16',
  'negative':'#ef4444','positive':'#fbbf24',
  '愤怒':'#ef4444','开心':'#fbbf24','悲伤':'#60a5fa','平淡':'#94a3b8','关切':'#60a5fa','疑问':'#c084fc','惊奇':'#c084fc','厌恶':'#84cc16',
  '消极':'#ef4444','积极':'#fbbf24','中性':'#94a3b8','很差':'#ef4444','较差':'#f97316','中等':'#94a3b8','较好':'#84cc16','很好':'#fbbf24'};
const MODALITY_MAP={mo_thecreator_vit:'Face',trpakov_vit:'Face',abhilash88:'Face',onnx_fer_resnet18:'Face',hsemotion_b0:'Face',hsemotion_b2:'Face',deepface_emotion:'Face',fer_default:'Face',
  'Chinese-Emotion':'Text','Erlangshen-110M':'Text','Erlangshen-330M':'Text','WJL110':'Text','UER-JD-Binary':'Text','UER-Dianping':'Text','UER-JD-Full':'Text',
  emotion2vec_plus_large:'Audio',emotion2vec_plus_base:'Audio',superb_wav2vec2_er:'Audio',sensevoice_small:'Audio',
  agcn:'Pose',ctrgcn:'Pose',bilstm:'Pose',stgcn:'Pose',simple:'Pose'};
function switchTab(t,el){
  currentTab=t;document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));el.classList.add('active');
  document.getElementById('videoBox').classList.toggle('hidden',t==='text'||t==='audio');
  document.getElementById('textBox').classList.toggle('hidden',t!=='text');
  document.getElementById('audioBox').classList.toggle('hidden',t!=='audio');
  document.getElementById('results').innerHTML='';
  if(t!=='audio'&&recording&&mediaRecorder){mediaRecorder.stop();recording=false;document.getElementById('recordBtn').textContent='🎤 开始录音';document.getElementById('recordBtn').style.background='#0f3460';document.getElementById('recordStatus').textContent='点击按钮开始录音';}
  if(t==='face'||t==='pose'){setTimeout(()=>{busy=false;send();},100);}
}
let micStream=null;
async function cam(){
  const v=document.getElementById('v'),cs=document.getElementById('camStatus');
  try{
    const stream=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480},audio:true});
    v.srcObject=stream;micStream=stream;
    cs.textContent='摄像头已开启';cs.className='cam-status cam-ok';
  }catch(err1){
    try{
      const stream=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480},audio:false});
      v.srcObject=stream;
      cs.textContent='摄像头已开启（无麦克风）';cs.className='cam-status cam-ok';
    }catch(err2){
      cs.textContent='摄像头不可用';cs.className='cam-status cam-err';
    }
  }
}
function send(){
  if(!ws||ws.readyState!==1||busy)return;
  if(currentTab==='text'||currentTab==='audio')return;
  const v=document.getElementById('v'),c=document.getElementById('c'),ctx=c.getContext('2d');
  ctx.drawImage(v,0,0,640,480);
  const t0=performance.now();
  ws.send(JSON.stringify({image:c.toDataURL('image/jpeg',0.5),mode:currentTab,_t0:t0}));
  busy=true;
  // Timeout: auto-reset after 10s to prevent stuck
  if(busyTimer)clearTimeout(busyTimer);
  busyTimer=setTimeout(()=>{busy=false;busyTimer=null;send();},10000);
}
function sendText(){
  if(!ws||ws.readyState!==1)return;
  const txt=document.getElementById('txt').value.trim();
  if(!txt)return;
  document.getElementById('results').innerHTML='<div class="loading">识别中</div>';
  ws.send(JSON.stringify({mode:'text',text:txt,_t0:performance.now()}));
}
let mediaRecorder=null,audioChunks=[],recording=false,recStream=null;
async function toggleRecord(){
  if(!recording){
    try{
      let stream=micStream;
      if(!stream||stream.getAudioTracks().length===0){stream=await navigator.mediaDevices.getUserMedia({audio:true});micStream=stream;}
      const clonedTracks=stream.getAudioTracks().map(t=>t.clone());
      if(clonedTracks.length===0){document.getElementById('recordStatus').textContent='麦克风不可用';return;}
      recStream=new MediaStream(clonedTracks);
      mediaRecorder=new MediaRecorder(recStream);
      audioChunks=[];
      mediaRecorder.ondataavailable=e=>{if(e.data.size>0)audioChunks.push(e.data);};
      mediaRecorder.onstop=async()=>{
        recStream.getTracks().forEach(t=>t.stop());recStream=null;
        const blob=new Blob(audioChunks,{type:'audio/webm'});
        const reader=new FileReader();
        reader.onload=()=>{
          if(!ws||ws.readyState!==1){document.getElementById('recordStatus').textContent='连接已断开，请重试';return;}
          document.getElementById('results').innerHTML='<div class="loading">识别中</div>';
          ws.send(JSON.stringify({mode:'audio',audio:reader.result,_t0:performance.now()}));
        };
        reader.readAsDataURL(blob);
      };
      mediaRecorder.start();recording=true;
      document.getElementById('recordBtn').textContent='⏹ 停止录音';document.getElementById('recordBtn').style.background='#c0392b';
      document.getElementById('recordStatus').textContent='录音中...';
    }catch(e){document.getElementById('recordStatus').textContent='麦克风权限被拒绝';}
  }else{
    mediaRecorder.stop();recording=false;
    document.getElementById('recordBtn').textContent='🎤 开始录音';document.getElementById('recordBtn').style.background='#0f3460';
    document.getElementById('recordStatus').textContent='识别中...';
  }
}
// 推荐模型列表（后端动态更新大小）
const RECOMMENDED_MODELS = {
  'mo_thecreator_vit': '⭐ 推荐',
  'trpakov_vit': '备选',
  'abhilash88': '评测',
  'Chinese-Emotion': '⭐ 推荐',
  'Erlangshen-110M': '备选',
  'Erlangshen-330M': '评测',
  'WJL110': '评测',
  'UER-JD-Binary': '评测',
  'UER-Dianping': '评测',
  'UER-JD-Full': '评测',
  'emotion2vec_plus_large': '⭐ 推荐',
  'emotion2vec_plus_base': '备选',
  'superb_wav2vec2_er': '评测',
  'sensevoice_small': '评测',
  'agcn': '⭐ 推荐',
  'ctrgcn': '备选',
  'bilstm': '评测',
  'stgcn': '评测',
  'simple': '规则',
};
let MODEL_SIZES = {};
let MODEL_MEMORY = {};

const MODEL_INFO={
  // Face
  mo_thecreator_vit:{desc:'👤 个人开发者 | 📊 FER2013（国外·3.6万张·7类） | 🏷️ 表情识别 | 🔧 视觉Transformer',url:'https://huggingface.co/mo-thecreator/vit-Facial-Expression-Recognition'},
  trpakov_vit:{desc:'👤 个人开发者 | 📊 FER2013（国外·3.6万张·7类） | 🏷️ 表情识别 | 🔧 视觉Transformer',url:'https://huggingface.co/trpakov/vit-face-expression'},
  abhilash88:{desc:'👤 个人开发者 | 📊 FER2013（国外·3.6万张·7类） | 🏷️ 表情识别 | 🔧 视觉Transformer',url:'https://huggingface.co/abhilash88/face-emotion-detection'},
  onnx_fer_resnet18:{desc:'👤 开源社区 | 📊 FER2013（国外·3.6万张·7类） | 🏷️ 表情识别 | 🔧 轻量级CNN',url:'https://onnx.ai'},
  hsemotion_b0:{desc:'👤 俄罗斯HSE大学 | 📊 AffectNet（国外·45万张·8类） | 🏷️ 表情识别 | 🔧 轻量级CNN',url:'https://github.com/HSE-asavchenko/face-emotion-recognition'},
  hsemotion_b2:{desc:'👤 俄罗斯HSE大学 | 📊 AffectNet（国外·45万张·8类） | 🏷️ 表情识别 | 🔧 中等CNN',url:'https://github.com/HSE-asavchenko/face-emotion-recognition'},
  deepface_emotion:{desc:'👤 土耳其开发者 | 📊 FER2013（国外·3.6万张·7类） | 🏷️ 表情识别 | 🔧 轻量级CNN',url:'https://github.com/serengil/deepface'},
  fer_default:{desc:'👤 开源社区 | 📊 FER2013（国外·3.6万张·7类） | 🏷️ 表情识别 | 🔧 TFLite轻量模型',url:'https://github.com/justinshenk/fer'},
  // Text
  'Chinese-Emotion':{desc:'👤 台湾开发者 | 📊 中文多情绪对话（国内·1.5万条·8类） | 🏷️ 情绪识别 | 🔧 多语言预训练模型',url:'https://huggingface.co/Johnson8187/Chinese-Emotion'},
  'Erlangshen-110M':{desc:'👤 IDEA研究院 | 📊 中文情感语料（国内·二分类） | 🏷️ 情感分析 | 🔧 中文预训练模型110M',url:'https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment'},
  'Erlangshen-330M':{desc:'👤 IDEA研究院 | 📊 中文情感语料（国内·二分类） | 🏷️ 情感分析 | 🔧 中文预训练模型330M',url:'https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-330M-Sentiment'},
  'WJL110':{desc:'👤 个人开发者 | 📊 中文情绪语料（国内·三分类） | 🏷️ 情绪识别 | 🔧 中文预训练模型',url:'https://huggingface.co/WJL110/emotion-classifier'},
  'UER-JD-Binary':{desc:'👤 UER框架 | 📊 京东评论（国内·二分类） | 🏷️ 情感分析 | 🔧 中文预训练模型',url:'https://huggingface.co/uer/roberta-base-finetuned-jd-binary-chinese'},
  'UER-Dianping':{desc:'👤 UER框架 | 📊 大众点评（国内·二分类） | 🏷️ 情感分析 | 🔧 中文预训练模型',url:'https://huggingface.co/uer/roberta-base-finetuned-dianping-chinese'},
  'UER-JD-Full':{desc:'👤 UER框架 | 📊 京东评论（国内·五分类1-5星） | 🏷️ 情感分析 | 🔧 中文预训练模型',url:'https://huggingface.co/uer/roberta-base-finetuned-jd-full-chinese'},
  // Audio
  emotion2vec_plus_large:{desc:'👤 阿里达摩院 | 📊 多语言语音（中英·10万小时） | 🏷️ 情感识别 | 🔧 自监督语音大模型',url:'https://modelscope.cn/models/iic/emotion2vec_plus_large'},
  emotion2vec_plus_base:{desc:'👤 阿里达摩院 | 📊 多语言语音（中英·10万小时） | 🏷️ 情感识别 | 🔧 自监督语音模型',url:'https://modelscope.cn/models/iic/emotion2vec_plus_base'},
  superb_wav2vec2_er:{desc:'👤 Facebook | 📊 IEMOCAP（国外英文·12小时·4类） | 🏷️ 情感识别 | 🔧 自监督语音模型',url:'https://huggingface.co/superb/wav2vec2-base-superb-er'},
  sensevoice_small:{desc:'👤 阿里达摩院 | 📊 多语言语音（中英日粤·100万小时） | 🏷️ 情绪/语言/事件 | 🔧 多功能语音模型',url:'https://modelscope.cn/models/iic/SenseVoiceSmall'},
  // Pose
  agcn:{desc:'👤 南洋理工 | 📊 NTU-RGBD（新加坡·5.6万·60类动作） | 🏷️ 骨架情绪识别 | 🔧 自适应图卷积',url:'https://arxiv.org/abs/1805.07694'},
  ctrgcn:{desc:'👤 中科院 | 📊 NTU-RGBD（新加坡·5.6万·60类动作） | 🏷️ 骨架情绪识别 | 🔧 拓扑细化图卷积',url:'https://github.com/Uason-Chen/CTR-GCN'},
  bilstm:{desc:'👤 基线模型 | 📊 IEMOCAP（国外英文·双人对话骨架） | 🏷️ 骨架情绪识别 | 🔧 双向LSTM',url:'-'},
  stgcn:{desc:'👤 开源社区 | 📊 NTU-RGBD（新加坡·5.6万·60类动作） | 🏷️ 骨架情绪识别 | 🔧 时空图卷积',url:'https://arxiv.org/abs/1801.07455'},
  simple:{desc:'👤 传统分类器 | 📊 上半身骨骼特征 | 🏷️ 三分类（positive/neutral/negative） | 🔧 可加载训练模型',url:'-'},
};

function emoColor(label){
  const l=(label||'').toLowerCase();
  return EMO_COLORS[l]||'#38bdf8';
}

function showResults(d){
  if(d.mode && d.mode !== currentTab)return;
  if(d.model_sizes) MODEL_SIZES = d.model_sizes;
  if(d.model_memory) MODEL_MEMORY = d.model_memory;

  const elapsed=d._t0 ? Math.round(performance.now()-d._t0) : 0;
  const r=document.getElementById('results');
  if(currentTab==='audio'){const rs=document.getElementById('recordStatus');if(rs)rs.textContent='点击按钮开始录音';}
  if(!d.results||Object.keys(d.results).length===0){
    // Empty results (e.g. pose buffer not full yet) - show status instead of stuck loading
    if(currentTab==='pose'){
      r.innerHTML='<div class="card"><div class="card-title">姿态采集中... ('+elapsed+'ms)</div><div class="card-label" style="font-size:14px;color:#64748b">需要累积 '+POSE_MIN_FRAMES+' 帧才能识别</div></div>';
    } else {
      r.innerHTML='';
    }
    return;
  }
  r.innerHTML='';

  // Group by modality
  const groups={};
  Object.entries(d.results).forEach(([name,data])=>{
    const mod=MODALITY_MAP[name]||'Other';
    if(!groups[mod])groups[mod]=[];
    groups[mod].push({name,data});
  });

  Object.entries(groups).forEach(([mod,items])=>{
    const gDiv=document.createElement('div');
    gDiv.className='results-group';
    const titleDiv=document.createElement('div');
    titleDiv.className='group-title';
    titleDiv.textContent=mod+' ('+items.length+' models'+(elapsed?' · '+elapsed+'ms':'')+')';
    gDiv.appendChild(titleDiv);

    items.forEach(({name,data})=>{
      const card=document.createElement('div');
      const isRecommended=RECOMMENDED_MODELS[name];
      card.className='card' + (isRecommended && isRecommended.indexOf('⭐')>=0 ? ' recommended' : '');
      const badgeClass=isRecommended && isRecommended.indexOf('评测')>=0 ? 'badge badge-eval' : 'badge';
      const badge=isRecommended ? '<span class="'+badgeClass+'">'+isRecommended+'</span>' : '';
      const size=MODEL_SIZES[name];
      const mem=MODEL_MEMORY[name];
      const diskLabel=size ? (size>=1000?(size/1000).toFixed(1)+'GB':size+'MB') : '';
      const memLabel=mem ? (mem>=1000?(mem/1000).toFixed(1)+'GB':mem+'MB') : '';
      const sizeLabel=diskLabel ? '<span class="size-tag">Disk '+diskLabel+'</span>' : '';
      const memLabelHtml=memLabel ? '<span class="size-tag mem">RAM '+memLabel+'</span>' : '';
      const emoC=emoColor(data.label);

      const titleDiv2=document.createElement('div');
      titleDiv2.className='card-title';
      titleDiv2.innerHTML=name+' '+badge+' '+sizeLabel+' '+memLabelHtml;
      card.appendChild(titleDiv2);

      // Model info (description + source URL)
      const info=MODEL_INFO[name];
      if(info){
        const infoDiv=document.createElement('div');
        infoDiv.className='model-info';
        const descSpan='<span class="model-desc">'+info.desc+'</span>';
        const urlLink=info.url&&info.url!=='-' ? '<a class="model-url" href="'+info.url+'" target="_blank" rel="noopener">source</a>' : '';
        infoDiv.innerHTML=descSpan+' '+urlLink;
        card.appendChild(infoDiv);
      }

      const labelDiv=document.createElement('div');
      labelDiv.className='card-label';
      labelDiv.style.color=emoC;
      labelDiv.textContent=data.label+' ('+data.conf.toFixed(3)+')';
      card.appendChild(labelDiv);

      if(data.probs&&Object.keys(data.probs).length>0){
        Object.entries(data.probs).sort((a,b)=>b[1]-a[1]).forEach(([n,v])=>{
          const p=(v*100).toFixed(1);
          const bc=emoColor(n);
          const dimV=v>.3?v>.6?1:.7:.4;
          const row=document.createElement('div');
          row.className='bar-row';
          row.innerHTML='<span class="bar-name">'+n+'</span><div class="bar-track"><div class="bar-fill" style="width:'+p+'%;background:'+bc+';opacity:'+dimV+'"></div></div><span class="bar-val">'+v.toFixed(3)+'</span>';
          card.appendChild(row);
        });
      }
      gDiv.appendChild(card);
    });
    r.appendChild(gDiv);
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
    if(busyTimer){clearTimeout(busyTimer);busyTimer=null;}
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

            await websocket.send(json.dumps({"mode": mode, "results": results, "model_sizes": _model_sizes, "model_memory": _model_memory, "_t0": data.get("_t0", 0)}))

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


def _safe_load_models(loader, modality_name):
    """Load one modality without taking down the whole app on dependency failure."""
    try:
        return loader()
    except Exception as e:
        print(f"[WARN] Failed to load {modality_name} models: {e}")
        return 0


def _cli_has_option(option_name: str) -> bool:
    """Return whether an option name is explicitly present in argv."""
    return option_name in sys.argv


def _port_is_available(port: int) -> bool:
    """Return whether a TCP port is available on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", port))
        except OSError:
            return False
    return True


def _find_available_port_pair(ws_port: int, https_port: int, max_tries: int = 20):
    """Find an available websocket/https port pair."""
    cur_ws = int(ws_port)
    cur_https = int(https_port)
    for _ in range(max_tries):
        if _port_is_available(cur_ws) and _port_is_available(cur_https):
            return cur_ws, cur_https
        cur_ws += 2
        cur_https += 2
    raise RuntimeError(
        f"Could not find a free port pair starting from ws={ws_port}, https={https_port}"
    )


def main():
    global POSE_MIN_FRAMES, POSE_USE_FRAMES, POSE_INTERVAL_SEC, POSE_CONFIRM_COUNT
    global POSE_NEUTRAL_THRESH, POSE_USE_MODEL, POSE_USE_SIMPLE
    global POSE_STATIC_NEUTRAL_ENABLED, POSE_CLASSIC_MODEL_PATH, POSE_CLASSIC_METADATA_PATH
    import argparse
    parser = argparse.ArgumentParser(description="多模态情绪识别模型评测平台")
    parser.add_argument("--pose-min-frames", type=int, default=64, help="姿态识别最少帧数 (默认: 64)")
    parser.add_argument("--pose-use-frames", type=int, default=96, help="送入模型的帧数 (默认: 96)")
    parser.add_argument("--pose-interval", type=float, default=0.5, help="识别间隔秒数 (默认: 0.5)")
    parser.add_argument("--pose-confirm", type=int, default=3, help="状态切换确认次数 (默认: 3)")
    parser.add_argument("--pose-neutral-thresh", type=float, default=0.2, help="neutral 优先级阈值 (默认: 0.2)")
    parser.add_argument("--pose-model", type=str, default="ctrgcn", choices=["ctrgcn", "agcn", "stgcn", "bilstm", "simple"], help="使用的模型 (默认: ctrgcn)")
    parser.add_argument("--pose-simple", action="store_true", help="使用简单规则分类器（优先级高于 --pose-model）")
    parser.add_argument("--pose-classic-model", type=str, default="", help="传统姿态分类模型路径（joblib/pkl）")
    parser.add_argument("--pose-classic-metadata", type=str, default="", help="传统姿态分类模型元数据路径（可选）")
    parser.add_argument("--pose-static-neutral", action="store_true", help="启用静止即 neutral 的启发式覆盖")
    parser.add_argument("--ws-port", type=int, default=8765, help="WebSocket 端口 (默认: 8765)")
    parser.add_argument("--https-port", type=int, default=8766, help="HTTPS 页面端口 (默认: 8766)")
    args, _ = parser.parse_known_args()
    POSE_MIN_FRAMES = args.pose_min_frames
    POSE_USE_FRAMES = args.pose_use_frames
    POSE_INTERVAL_SEC = args.pose_interval
    POSE_CONFIRM_COUNT = args.pose_confirm
    POSE_NEUTRAL_THRESH = args.pose_neutral_thresh
    POSE_USE_MODEL = args.pose_model
    POSE_USE_SIMPLE = args.pose_simple or (args.pose_model == "simple")
    POSE_CLASSIC_MODEL_PATH = args.pose_classic_model
    POSE_CLASSIC_METADATA_PATH = args.pose_classic_metadata
    POSE_STATIC_NEUTRAL_ENABLED = args.pose_static_neutral

    if POSE_USE_SIMPLE:
        if not _cli_has_option("--pose-min-frames"):
            POSE_MIN_FRAMES = POSE_SIMPLE_DEFAULT_MIN_FRAMES
        if not _cli_has_option("--pose-use-frames"):
            POSE_USE_FRAMES = POSE_SIMPLE_DEFAULT_USE_FRAMES
        if not _cli_has_option("--pose-interval"):
            POSE_INTERVAL_SEC = POSE_SIMPLE_DEFAULT_INTERVAL_SEC
        if not _cli_has_option("--pose-confirm"):
            POSE_CONFIRM_COUNT = POSE_SIMPLE_DEFAULT_CONFIRM_COUNT

    local_ip = get_local_ip()
    ws_port, https_port = _find_available_port_pair(args.ws_port, args.https_port)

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

    face_count = _safe_load_models(load_all_face_models, "face")
    simple_pose_ready = load_simple_pose_backend()
    pose_count = _safe_load_models(load_all_pose_models, "pose")
    text_count = _safe_load_models(load_all_text_models, "text")
    audio_count = _safe_load_models(load_all_audio_models, "audio")

    # Print summary
    print("\n" + "=" * 50)
    print("  MODEL STATUS SUMMARY")
    print("=" * 50)
    print(f"  Face:  {face_count} models loaded")
    print(f"  Pose:  {pose_count} models loaded" + (" + Simple Rule Classifier" if POSE_USE_SIMPLE else ""))
    print(f"  Pose simple backend: {'ready' if simple_pose_ready else 'unavailable'}")
    print(f"  Text:  {text_count} models loaded")
    print(f"  Audio: {audio_count} models loaded")
    if POSE_USE_SIMPLE:
        print("-" * 50)
        print("  [INFO] Using Simple Pose Backend (3-class upper-body emotion)")
        print("    - Features: handcrafted upper-body statistics")
        print("    - Classes: positive / neutral / negative")
        print(f"    - Runtime defaults: min_frames={POSE_MIN_FRAMES}, use_frames={POSE_USE_FRAMES}, interval={POSE_INTERVAL_SEC}, confirm={POSE_CONFIRM_COUNT}")
        if _pose_traditional_classifier is not None:
            print("    - Backend: traditional classifier")
        else:
            print("    - Backend: rule-based fallback")
    print("-" * 50)
    print("  Model sizes:")
    for name, size in sorted(_model_sizes.items()):
        tag = "[*]" if name in ("mo_thecreator_vit", "Chinese-Emotion", "emotion2vec_plus_large", "agcn") else "   "
        size_str = f"{size/1000:.1f}GB" if size >= 1000 else f"{size}MB"
        mem = _model_memory.get(name)
        if mem is None or mem == 0:
            # Fallback: estimate memory as ~1.5x disk size
            mem = round(size * 1.5, 1)
            _model_memory[name] = mem
        mem_str = f" -> 内存 {mem/1000:.1f}GB" if mem >= 1000 else f" -> 内存 {mem}MB"
        print(f"  {tag} {name}: 磁盘 {size_str}{mem_str}")
    print("=" * 50)

    total = face_count + pose_count + text_count + audio_count
    if total == 0:
        print("  [WARN] No models loaded! Check errors above.")
    else:
        print(f"  [OK] {total} models ready")
    print("=" * 50 + "\n")

    # HTML - replace placeholder port with actual port
    html = HTML.replace("WS_PORT", str(ws_port)).replace("WS_POSE_MIN_FRAMES", str(POSE_MIN_FRAMES))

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
    print("  使用简单分类器：")
    print("    python scripts/multimodal_eval_app.py --pose-simple")
    print("    或")
    print("    python scripts/multimodal_eval_app.py --pose-model simple")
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
        try:
            import websockets
        except ImportError as e:
            raise RuntimeError(
                "websockets is required to run the realtime app. Install it with: pip install websockets"
            ) from e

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
