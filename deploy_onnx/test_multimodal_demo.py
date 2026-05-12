import argparse
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
TEXT_DIR = ROOT / "text"
AUDIO_DIR = ROOT / "audio"
FACE_DIR = ROOT / "face"
POSE_DIR = ROOT / "pose"

sys.path.insert(0, str(TEXT_DIR))
sys.path.insert(0, str(AUDIO_DIR))
sys.path.insert(0, str(FACE_DIR))
sys.path.insert(0, str(POSE_DIR))

from infer_text import build_runtime_engine as build_text_runtime_engine  # type: ignore
from infer_text import predict_text as predict_text_result  # type: ignore
from infer_audio import MODEL_SAMPLE_RATE  # type: ignore
from infer_audio import build_runtime_engine as build_audio_runtime_engine  # type: ignore
from infer_audio import predict_audio as predict_audio_result  # type: ignore
from infer_audio import resample_linear as resample_audio_linear  # type: ignore
from infer_audio import rms_energy as audio_rms_energy  # type: ignore
from infer_face import build_runtime_engine as build_face_runtime_engine  # type: ignore
from infer_face import infer_image as infer_face_image  # type: ignore
from infer_pose import build_runtime_engine as build_pose_runtime_engine  # type: ignore
from infer_pose import close_runtime_engine as close_pose_runtime_engine  # type: ignore
from infer_pose import predict_frame as predict_pose_frame  # type: ignore


@dataclass
class ModalityState:
    label: str = "waiting"
    score: float = 0.0
    extra: str = ""
    updated_at: float = 0.0


def now_str() -> str:
    return time.strftime("%H:%M:%S")


def update_state(state: ModalityState, label: str, score: float, extra: str = "") -> None:
    state.label = label
    state.score = float(score)
    state.extra = extra
    state.updated_at = time.time()


def open_camera(camera_id: int, width: int, height: int):
    cap = cv2.VideoCapture(camera_id, cv2.CAP_ANY)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_id}")
    if width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def read_text_input_worker(text_state: ModalityState, stop_event: threading.Event, engine):
    while not stop_event.is_set():
        try:
            line = input().strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line.lower() in {"exit", "quit", "q"}:
            stop_event.set()
            break
        result = predict_text_result(engine, line)
        update_state(text_state, result["label"], result["score"], extra=line[:30])
        print(f"[{now_str()}][text] {result['label']} {result['score']:.3f} | {line}", flush=True)


def audio_worker(audio_state: ModalityState, stop_event: threading.Event, engine, window_seconds: float, hop_seconds: float, min_rms: float):
    try:
        import sounddevice as sd
    except ImportError as e:
        raise RuntimeError("Please install sounddevice first: pip install sounddevice") from e

    sample_rate = 16000
    window_samples = int(window_seconds * sample_rate)
    hop_samples = int(hop_seconds * sample_rate)
    audio_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=32)
    audio_buffer = np.zeros(0, dtype=np.float32)

    def callback(indata, frames, time_info, status):
        if status:
            return
        mono = indata[:, 0].astype(np.float32, copy=True)
        try:
            audio_q.put_nowait(mono)
        except queue.Full:
            pass

    with sd.InputStream(channels=1, samplerate=sample_rate, blocksize=hop_samples, dtype="float32", callback=callback):
        while not stop_event.is_set():
            try:
                block = audio_q.get(timeout=0.5)
            except queue.Empty:
                continue
            audio_buffer = np.concatenate([audio_buffer, block])
            max_keep = max(window_samples * 3, window_samples + hop_samples)
            if audio_buffer.size > max_keep:
                audio_buffer = audio_buffer[-max_keep:]
            if audio_buffer.size < window_samples:
                continue
            chunk = audio_buffer[-window_samples:]
            energy = audio_rms_energy(chunk)
            if energy < min_rms:
                continue
            chunk_16k = resample_audio_linear(chunk, sample_rate, MODEL_SAMPLE_RATE)
            result = predict_audio_result(engine, chunk_16k, top_k=4)
            update_state(audio_state, result["label"], result["score"], extra=f"rms={energy:.4f}")


def draw_dashboard(frame: np.ndarray, states: Dict[str, ModalityState]) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    panel_h = 150
    cv2.rectangle(out, (0, h - panel_h), (w, h), (20, 20, 20), thickness=-1)
    lines = [
        f"Text : {states['text'].label} ({states['text'].score:.2f}) {states['text'].extra}",
        f"Audio: {states['audio'].label} ({states['audio'].score:.2f}) {states['audio'].extra}",
        f"Face : {states['face'].label} ({states['face'].score:.2f}) {states['face'].extra}",
        f"Pose : {states['pose'].label} ({states['pose'].score:.2f}) {states['pose'].extra}",
        "Type text in terminal. Press q in window or type exit to stop.",
    ]
    y = h - panel_h + 28
    for line in lines:
        cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)
        y += 28
    return out


def run_text_only(engine) -> None:
    print("Text-only demo started.")
    print("Type text in terminal. Type 'exit' to stop.")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nStopped.")
            return
        if not line:
            continue
        if line.lower() in {"exit", "quit", "q"}:
            print("Stopped.")
            return
        result = predict_text_result(engine, line)
        print(f"[{now_str()}][text] {result['label']} {result['score']:.3f} | {line}", flush=True)


def run_audio_only(args, engine) -> None:
    stop_event = threading.Event()
    state = ModalityState()
    thread = threading.Thread(
        target=audio_worker,
        args=(state, stop_event, engine, args.audio_window_seconds, args.audio_hop_seconds, args.audio_min_rms),
        daemon=True,
    )
    thread.start()
    print("Audio-only demo started.")
    print("Speak into microphone. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(0.5)
            if state.updated_at > 0:
                print(f"[{now_str()}][audio] {state.label} {state.score:.3f} {state.extra}", flush=True)
                state.updated_at = 0.0
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        stop_event.set()


def run_camera_only(args, mode: str, face_engine=None, pose_engine=None) -> None:
    cap = open_camera(args.camera_id, args.camera_width, args.camera_height)
    win_name = f"{mode.capitalize()} Demo"
    print(f"{mode.capitalize()}-only demo started.")
    print("Press 'q' in the video window to stop.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out = frame
            if mode == "face":
                result = infer_face_image(face_engine, frame)
                if result["status"] == "ok":
                    cv2.putText(out, f"{result['dominant_emotion']} {result['confidence']:.2f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 220, 50), 2)
            elif mode == "pose":
                out, result = predict_pose_frame(pose_engine, frame)
                if result is not None:
                    cv2.putText(out, f"{result['label']} {result['score']:.2f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 220, 50), 2)
            cv2.imshow(win_name, out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if pose_engine is not None:
            close_pose_runtime_engine(pose_engine)
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser("Realtime ONNX demo using deploy_onnx assets")
    parser.add_argument(
        "--modality",
        type=str,
        default="all",
        choices=["all", "text", "audio", "face", "pose"],
        help="Choose which modality to test",
    )
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--camera-width", type=int, default=960)
    parser.add_argument("--camera-height", type=int, default=540)
    parser.add_argument("--audio-window-seconds", type=float, default=2.0)
    parser.add_argument("--audio-hop-seconds", type=float, default=0.5)
    parser.add_argument("--audio-min-rms", type=float, default=0.003)
    parser.add_argument("--pose-window", type=int, default=96)
    return parser.parse_args()


def main():
    args = parse_args()

    if args.modality == "text":
        text_engine = build_text_runtime_engine(model_dir=str(TEXT_DIR))
        run_text_only(text_engine)
        return

    if args.modality == "audio":
        audio_engine = build_audio_runtime_engine(model_dir=str(AUDIO_DIR))
        run_audio_only(args, audio_engine)
        return

    if args.modality == "face":
        face_engine = build_face_runtime_engine(model_path=str(FACE_DIR / "model.onnx"))
        run_camera_only(args, "face", face_engine=face_engine)
        return

    if args.modality == "pose":
        pose_engine = build_pose_runtime_engine(model_path=str(POSE_DIR / "model.onnx"), pose_window=args.pose_window)
        run_camera_only(args, "pose", pose_engine=pose_engine)
        return

    stop_event = threading.Event()
    states = {
        "text": ModalityState(),
        "audio": ModalityState(),
        "face": ModalityState(),
        "pose": ModalityState(),
    }

    text_engine = build_text_runtime_engine(model_dir=str(TEXT_DIR))
    audio_engine = build_audio_runtime_engine(model_dir=str(AUDIO_DIR))
    face_engine = build_face_runtime_engine(model_path=str(FACE_DIR / "model.onnx"))
    pose_engine = build_pose_runtime_engine(model_path=str(POSE_DIR / "model.onnx"), pose_window=args.pose_window)

    text_thread = threading.Thread(
        target=read_text_input_worker,
        args=(states["text"], stop_event, text_engine),
        daemon=True,
    )
    audio_thread = threading.Thread(
        target=audio_worker,
        args=(states["audio"], stop_event, audio_engine, args.audio_window_seconds, args.audio_hop_seconds, args.audio_min_rms),
        daemon=True,
    )
    text_thread.start()
    audio_thread.start()

    cap = open_camera(args.camera_id, args.camera_width, args.camera_height)
    print("Realtime ONNX multimodal demo started.")
    print("Type text in terminal for text emotion. Press 'q' in the video window to stop.")

    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                break

            face_result = infer_face_image(face_engine, frame)
            face_frame = frame
            if face_result["status"] == "ok":
                update_state(states["face"], face_result["dominant_emotion"], face_result["confidence"])
            elif face_result["status"] == "no_face":
                update_state(states["face"], "no_face", 0.0)

            pose_frame, pose_result = predict_pose_frame(pose_engine, face_frame)
            if pose_result is not None:
                if pose_result["label"] == "collecting":
                    update_state(states["pose"], "collecting", 0.0, extra=f"frames={pose_result.get('extra', {}).get('frames', 0)}")
                else:
                    update_state(
                        states["pose"],
                        pose_result["label"],
                        pose_result["score"],
                        extra=f"frames={pose_result.get('extra', {}).get('frames', 0)}",
                    )

            dashboard = draw_dashboard(pose_frame, states)
            cv2.imshow("Multimodal Emotion Demo ONNX", dashboard)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stop_event.set()
        cap.release()
        close_pose_runtime_engine(pose_engine)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
