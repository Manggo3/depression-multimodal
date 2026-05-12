import base64
import io
import sys
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parent
TEXT_DIR = ROOT / "text"
AUDIO_DIR = ROOT / "audio"
FACE_DIR = ROOT / "face"
POSE_DIR = ROOT / "pose"

for module_dir in (TEXT_DIR, AUDIO_DIR, FACE_DIR, POSE_DIR):
    sys.path.insert(0, str(module_dir))

from infer_text import build_runtime_engine as build_text_runtime_engine  # type: ignore
from infer_text import predict_text  # type: ignore
from infer_audio import MODEL_SAMPLE_RATE  # type: ignore
from infer_audio import build_runtime_engine as build_audio_runtime_engine  # type: ignore
from infer_audio import predict_audio, resample_linear  # type: ignore
from infer_face import build_runtime_engine as build_face_runtime_engine  # type: ignore
from infer_face import infer_image as infer_face_image  # type: ignore
from infer_pose import build_runtime_engine as build_pose_runtime_engine  # type: ignore
from infer_pose import close_runtime_engine as close_pose_runtime_engine  # type: ignore
from infer_pose import predict_frame as predict_pose_frame  # type: ignore


API_TIMEZONE = timezone(timedelta(hours=8))

TEXT_ROUTE = "/api/v1/text/infer"
AUDIO_ROUTE = "/api/v1/audio/infer"
FACE_ROUTE = "/api/v1/emotion-recognition/frame-infer"
POSE_FRAME_ROUTE = "/api/v1/pose/frame-infer"


class TextInferRequest(BaseModel):
    text: str = Field(..., description="Input text content")
    session_id: Optional[str] = Field(default=None)
    frame_id: Optional[str] = Field(default=None)
    timestamp: Optional[str] = Field(default=None, description="ISO 8601 timestamp")


class AudioInferRequest(BaseModel):
    audio_base64: str = Field(..., description="Base64 encoded audio bytes")
    audio_format: str = Field(..., description="Audio format, e.g. wav/flac/ogg/pcm_f32le")
    sampling_rate: Optional[int] = Field(default=None, description="Sampling rate for raw PCM")
    session_id: Optional[str] = Field(default=None)
    frame_id: Optional[str] = Field(default=None)
    timestamp: Optional[str] = Field(default=None, description="ISO 8601 timestamp")


class FrameInferRequest(BaseModel):
    image_base64: str = Field(..., description="Base64 encoded image bytes")
    image_format: str = Field(..., description="Image format, e.g. jpeg/png")
    session_id: Optional[str] = Field(default=None)
    frame_id: Optional[str] = Field(default=None)
    timestamp: Optional[str] = Field(default=None, description="ISO 8601 timestamp")


class LazyRuntimeStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: Dict[str, Any] = {}
        self._pose_engines: Dict[str, Any] = {}

    def get_text_engine(self):
        return self._get_cached(
            "text",
            lambda: build_text_runtime_engine(model_dir=str(TEXT_DIR), model_path=str(TEXT_DIR / "model.onnx")),
        )

    def get_audio_engine(self):
        return self._get_cached(
            "audio",
            lambda: build_audio_runtime_engine(model_dir=str(AUDIO_DIR), model_path=str(AUDIO_DIR / "model.onnx")),
        )

    def get_face_engine(self):
        return self._get_cached(
            "face",
            lambda: build_face_runtime_engine(model_path=str(FACE_DIR / "model.onnx")),
        )

    def get_pose_engine(self, session_id: Optional[str] = None):
        key = str(session_id).strip() if session_id else "default"
        engine = self._pose_engines.get(key)
        if engine is not None:
            return engine
        with self._lock:
            engine = self._pose_engines.get(key)
            if engine is None:
                engine = build_pose_runtime_engine(model_path=str(POSE_DIR / "model.onnx"))
                self._pose_engines[key] = engine
        return engine

    def shutdown(self) -> None:
        with self._lock:
            for engine in self._pose_engines.values():
                try:
                    close_pose_runtime_engine(engine)
                except Exception:
                    pass
            self._pose_engines.clear()
            self._cache.clear()

    def _get_cached(self, key: str, builder):
        engine = self._cache.get(key)
        if engine is not None:
            return engine
        with self._lock:
            engine = self._cache.get(key)
            if engine is None:
                engine = builder()
                self._cache[key] = engine
        return engine


runtime_store = LazyRuntimeStore()
app = FastAPI(title="Deploy ONNX API Server", version="1.0.0")


def now_iso() -> str:
    return datetime.now(API_TIMEZONE).isoformat(timespec="seconds")


def build_request_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def ok_response(result: Dict[str, Any], request_id: str) -> Dict[str, Any]:
    return {
        "code": 0,
        "message": "ok",
        "data": {"result": result},
        "request_id": request_id,
        "timestamp": now_iso(),
    }


def error_response(code: int, message: str, request_id: str) -> Dict[str, Any]:
    return {
        "code": code,
        "message": message,
        "data": None,
        "request_id": request_id,
        "timestamp": now_iso(),
    }


def decode_base64_image(image_base64: str) -> np.ndarray:
    try:
        raw = base64.b64decode(image_base64, validate=True)
    except Exception as e:
        raise ValueError("invalid_image_base64") from e
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("invalid_image_bytes")
    return image


def decode_audio_to_16k_mono(audio_base64: str, audio_format: str, sampling_rate: Optional[int]) -> np.ndarray:
    try:
        raw = base64.b64decode(audio_base64, validate=True)
    except Exception as e:
        raise ValueError("invalid_audio_base64") from e

    fmt = str(audio_format).strip().lower()
    if fmt in {"wav", "flac", "ogg"}:
        try:
            import soundfile as sf
        except ImportError as e:
            raise RuntimeError("soundfile_not_installed") from e
        try:
            audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        except Exception as e:
            raise ValueError("invalid_audio_bytes") from e
    elif fmt == "pcm_f32le":
        if not sampling_rate or int(sampling_rate) <= 0:
            raise ValueError("invalid_sampling_rate")
        try:
            audio = np.frombuffer(raw, dtype=np.float32)
        except Exception as e:
            raise ValueError("invalid_audio_bytes") from e
        sr = int(sampling_rate)
    else:
        raise ValueError("invalid_audio_format")

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    if audio.size == 0:
        raise ValueError("empty_audio")
    if sr != MODEL_SAMPLE_RATE:
        audio = resample_linear(audio, sr, MODEL_SAMPLE_RATE)
    return audio.astype(np.float32, copy=False)


def build_pose_no_person_result() -> Dict[str, Any]:
    return {
        "status": "no_pose",
        "modality": "pose",
        "label": "no_pose",
        "score": 0.0,
        "extra": {},
        "timestamp": now_iso(),
    }


@app.on_event("shutdown")
def on_shutdown() -> None:
    runtime_store.shutdown()


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "code": 0,
        "message": "ok",
        "data": {"status": "ok", "service": "deploy_onnx_api"},
        "request_id": build_request_id("req-health"),
        "timestamp": now_iso(),
    }


@app.post(TEXT_ROUTE)
def text_infer(request: TextInferRequest) -> Dict[str, Any]:
    request_id = build_request_id("req-text")
    if not request.text or not request.text.strip():
        return error_response(4001, "empty_text", request_id)

    try:
        engine = runtime_store.get_text_engine()
        result = predict_text(engine, request.text.strip())
        return ok_response(result, request_id)
    except Exception:
        return error_response(5001, "model_inference_failed", request_id)


@app.post(AUDIO_ROUTE)
def audio_infer(request: AudioInferRequest) -> Dict[str, Any]:
    request_id = build_request_id("req-audio")
    try:
        audio_16k = decode_audio_to_16k_mono(
            request.audio_base64,
            request.audio_format,
            request.sampling_rate,
        )
    except RuntimeError as e:
        return error_response(5002, str(e), request_id)
    except ValueError as e:
        return error_response(4002, str(e), request_id)

    try:
        engine = runtime_store.get_audio_engine()
        result = predict_audio(engine, audio_16k)
        return ok_response(result, request_id)
    except Exception:
        return error_response(5001, "model_inference_failed", request_id)


@app.post(FACE_ROUTE)
def face_frame_infer(request: FrameInferRequest) -> Dict[str, Any]:
    request_id = build_request_id("req-face")
    image_format = request.image_format.strip().lower()
    if image_format not in {"jpg", "jpeg", "png", "bmp"}:
        return error_response(4001, "invalid_image_format", request_id)

    try:
        frame = decode_base64_image(request.image_base64)
    except ValueError as e:
        return error_response(4002, str(e), request_id)

    try:
        engine = runtime_store.get_face_engine()
        result = infer_face_image(engine, frame)
        return ok_response(result, request_id)
    except Exception:
        return error_response(5001, "model_inference_failed", request_id)


@app.post(POSE_FRAME_ROUTE)
def pose_frame_infer(request: FrameInferRequest) -> Dict[str, Any]:
    request_id = build_request_id("req-pose")
    image_format = request.image_format.strip().lower()
    if image_format not in {"jpg", "jpeg", "png", "bmp"}:
        return error_response(4001, "invalid_image_format", request_id)

    try:
        frame = decode_base64_image(request.image_base64)
    except ValueError as e:
        return error_response(4002, str(e), request_id)

    try:
        engine = runtime_store.get_pose_engine(request.session_id)
        _, result = predict_pose_frame(engine, frame)
        if result is None:
            result = build_pose_no_person_result()
        return ok_response(result, request_id)
    except Exception:
        return error_response(5001, "model_inference_failed", request_id)
