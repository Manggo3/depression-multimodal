import argparse
import collections
import os
import queue
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, List, Tuple

import numpy as np


DEFAULT_MODEL_ID = "superb/wav2vec2-base-superb-er"
MODEL_SAMPLE_RATE = 16000

# Map common short labels to readable names.
LABEL_MAP = {
    "ang": "angry",
    "hap": "happy",
    "neu": "neutral",
    "sad": "sad",
    "angry": "angry",
    "happy": "happy",
    "neutral": "neutral",
}


@dataclass
class PredResult:
    label: str
    score: float
    topk: List[Tuple[str, float]]


class LabelSmoother:
    def __init__(self, window: int) -> None:
        self.labels: Deque[str] = collections.deque(maxlen=max(1, window))

    def update(self, label: str) -> str:
        self.labels.append(label)
        return collections.Counter(self.labels).most_common(1)[0][0]


def to_readable_label(raw: str) -> str:
    key = raw.strip().lower()
    return LABEL_MAP.get(key, key)


def format_label(raw: str, label_format: str) -> str:
    key = raw.strip().lower()
    if label_format == "official":
        return key
    return to_readable_label(key)


def rms_energy(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x))))


def resample_linear(x: np.ndarray, in_sr: int, out_sr: int) -> np.ndarray:
    if in_sr == out_sr:
        return x.astype(np.float32, copy=False)
    if x.size == 0:
        return x.astype(np.float32)
    out_len = max(1, int(round(x.size * out_sr / in_sr)))
    old_pos = np.linspace(0.0, 1.0, num=x.size, dtype=np.float64)
    new_pos = np.linspace(0.0, 1.0, num=out_len, dtype=np.float64)
    y = np.interp(new_pos, old_pos, x.astype(np.float64, copy=False))
    return y.astype(np.float32)


def load_audio_file(audio_path: Path) -> Tuple[np.ndarray, int]:
    try:
        import soundfile as sf
    except ImportError as e:
        raise RuntimeError("soundfile is required for file mode. Install with: pip install soundfile") from e

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = np.mean(wav, axis=1)
    return wav.astype(np.float32, copy=False), int(sr)


def build_classifier(model_id: str, device: str):
    try:
        import torch
        from transformers import pipeline
        from transformers.utils import logging as tf_logging
    except ImportError as e:
        raise RuntimeError(
            "Please install dependencies first: pip install transformers torch sounddevice numpy"
        ) from e

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is not available.")
        device_id = 0
    else:
        device_id = -1

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    tf_logging.set_verbosity_error()
    tf_logging.disable_progress_bar()

    try:
        clf = pipeline("audio-classification", model=model_id, device=device_id)
        return clf
    except OSError as e:
        if getattr(e, "errno", None) == 9:
            raise RuntimeError(
                "Model load failed due to Windows console handle issue (OSError 9). "
                "Run with env: set HF_HUB_DISABLE_PROGRESS_BARS=1"
            ) from e
        raise


def predict_emotion(clf, audio_16k: np.ndarray, top_k: int, label_format: str) -> PredResult:
    preds = clf({"array": audio_16k, "sampling_rate": MODEL_SAMPLE_RATE}, top_k=top_k)
    if not preds:
        return PredResult(label="unknown", score=0.0, topk=[])

    best = preds[0]
    best_label = format_label(str(best.get("label", "unknown")), label_format)
    best_score = float(best.get("score", 0.0))

    topk: List[Tuple[str, float]] = []
    for p in preds:
        label = format_label(str(p.get("label", "unknown")), label_format)
        score = float(p.get("score", 0.0))
        topk.append((label, score))

    return PredResult(label=best_label, score=best_score, topk=topk)


def run_file(args: argparse.Namespace, clf) -> None:
    audio_path = Path(args.audio_file).expanduser().resolve()
    print(f"[Init] File mode: {audio_path}", flush=True)

    wav, sr = load_audio_file(audio_path)
    energy = rms_energy(wav)
    if energy < args.min_rms:
        print(f"[Info] Low energy audio (rms={energy:.5f}), still running inference.", flush=True)

    wav_16k = resample_linear(wav, sr, MODEL_SAMPLE_RATE)
    pred = predict_emotion(clf, wav_16k, args.top_k, args.label_format)
    top_text = ", ".join([f"{l}:{s:.4f}" for l, s in pred.topk])

    print(f"[Result] emotion={pred.label}, score={pred.score:.4f}, rms={energy:.5f}", flush=True)
    print(f"[Result] topk: {top_text}", flush=True)


def run_realtime(args: argparse.Namespace, clf) -> None:
    print("[Init] Starting realtime audio emotion inference...", flush=True)
    try:
        import sounddevice as sd
    except ImportError as e:
        raise RuntimeError("sounddevice is required. Install with: pip install sounddevice") from e

    if args.list_devices:
        print("[Init] Listing input/output devices:", flush=True)
        print(sd.query_devices(), flush=True)
        return

    print("[Init] Querying input device...", flush=True)
    if args.device_index is not None:
        input_info = sd.query_devices(args.device_index, "input")
    else:
        input_info = sd.query_devices(None, "input")
    stream_sr = int(args.sample_rate or input_info["default_samplerate"])

    window_samples = int(args.window_seconds * stream_sr)
    hop_samples = int(args.hop_seconds * stream_sr)
    if window_samples <= 0 or hop_samples <= 0:
        raise ValueError("window-seconds and hop-seconds must be > 0")

    smoother = LabelSmoother(args.smoothing_window)
    audio_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=32)

    def callback(indata, frames, time_info, status):
        if status:
            print(f"[AudioWarning] {status}", flush=True)
        mono = indata[:, 0].astype(np.float32, copy=True)
        try:
            audio_q.put_nowait(mono)
        except queue.Full:
            pass

    print(f"Model: {args.model_id}", flush=True)
    print(f"Input device: {input_info['name']}", flush=True)
    print(f"Input sample rate: {stream_sr}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    audio_buffer = np.zeros(0, dtype=np.float32)
    consumed_since_infer = 0

    with sd.InputStream(
        device=args.device_index,
        channels=1,
        samplerate=stream_sr,
        blocksize=hop_samples,
        dtype="float32",
        callback=callback,
    ):
        try:
            while True:
                block = audio_q.get(timeout=1.0)
                audio_buffer = np.concatenate([audio_buffer, block])
                consumed_since_infer += block.size

                max_keep = max(window_samples * 3, window_samples + hop_samples)
                if audio_buffer.size > max_keep:
                    audio_buffer = audio_buffer[-max_keep:]

                if consumed_since_infer < hop_samples:
                    continue
                consumed_since_infer = 0

                if audio_buffer.size < window_samples:
                    continue

                chunk = audio_buffer[-window_samples:]
                energy = rms_energy(chunk)
                if energy < args.min_rms:
                    print(f"[{time.strftime('%H:%M:%S')}] silence (rms={energy:.5f})", flush=True)
                    continue

                chunk_16k = resample_linear(chunk, stream_sr, MODEL_SAMPLE_RATE)
                pred = predict_emotion(clf, chunk_16k, args.top_k, args.label_format)
                smooth = smoother.update(pred.label)
                top_text = ", ".join([f"{l}:{s:.2f}" for l, s in pred.topk])
                print(
                    f"[{time.strftime('%H:%M:%S')}] emotion={pred.label} "
                    f"(smooth={smooth}, score={pred.score:.3f}, rms={energy:.5f}) | topk: {top_text}",
                    flush=True,
                )
        except KeyboardInterrupt:
            print("\nStopped.", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Speech emotion recognition (realtime + local file)")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])

    parser.add_argument("--audio-file", type=str, default="", help="Analyze one local audio file and exit")

    parser.add_argument("--device-index", type=int, default=None, help="Microphone device index")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Input stream sample rate")
    parser.add_argument("--window-seconds", type=float, default=2.0, help="Audio window length for each prediction")
    parser.add_argument("--hop-seconds", type=float, default=0.5, help="Prediction interval")
    parser.add_argument("--smoothing-window", type=int, default=6, help="Majority-vote smoothing window")
    parser.add_argument("--top-k", type=int, default=4, help="How many labels to display")
    parser.add_argument(
        "--label-format",
        type=str,
        default="official",
        choices=["official", "readable"],
        help="official: model original labels (e.g. ang/hap/neu/sad), readable: mapped labels.",
    )
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    parser.add_argument(
        "--min-rms",
        type=float,
        default=0.003,
        help="Silence threshold. Larger value means stricter speech detection.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        # Listing devices should not require model load.
        if args.list_devices and not args.audio_file:
            try:
                import sounddevice as sd
            except ImportError as e:
                raise RuntimeError("sounddevice is required. Install with: pip install sounddevice") from e
            print(sd.query_devices(), flush=True)
            return

        print("[Init] Loading transformers pipeline...", flush=True)
        clf = build_classifier(args.model_id, args.device)
        print("[Init] Model loaded.", flush=True)

        if args.audio_file:
            run_file(args, clf)
        else:
            run_realtime(args, clf)
    except Exception as e:
        print("[Fatal] audio inference exited with exception:", flush=True)
        print(f"[Fatal] type={type(e).__name__}, detail={e!r}", flush=True)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
