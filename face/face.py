import argparse
import collections
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort


EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)


def preprocess_gray_face(face_gray: np.ndarray) -> np.ndarray:
    face = cv2.resize(face_gray, (48, 48), interpolation=cv2.INTER_LINEAR)
    face = face.astype(np.float32) / 255.0
    face = np.expand_dims(face, axis=0)  # (1, 48, 48)
    face = (face - 0.5) / 0.5
    face = np.expand_dims(face, axis=0)  # (1, 1, 48, 48)
    return face.astype(np.float32)


def find_model_path(cli_model_path: Optional[str]) -> Path:
    if cli_model_path:
        p = Path(cli_model_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Model file not found: {p}")
        return p

    here = Path(__file__).resolve().parent
    project_root = here.parent
    candidates = [
        here / "fer_resnet18.onnx",
        here / "kdef_resnet18_color.onnx",
        project_root / "faec_xwj" / "fer_resnet18.onnx",
        project_root / "faec_xwj" / "kdef_resnet18_color.onnx",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "No ONNX model found. Expected one of: "
        f"{candidates[0]} or {candidates[1]}. "
        "You can also pass --model-path."
    )


def open_camera(camera_id: int, camera_backend: str, max_probe: int = 10):
    backend_map = {
        "auto": [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY],
        "dshow": [cv2.CAP_DSHOW],
        "msmf": [cv2.CAP_MSMF],
        "any": [cv2.CAP_ANY],
    }
    backends = backend_map[camera_backend]
    ids = [camera_id] if camera_id >= 0 else list(range(max_probe))
    tried = []

    for cam_id in ids:
        for backend in backends:
            cap = cv2.VideoCapture(cam_id, backend)
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    return cap, cam_id, backend, tried
            cap.release()
            tried.append((cam_id, backend))
    return None, None, None, tried


def choose_primary_face(faces, prev_center: Optional[Tuple[float, float]]):
    if len(faces) == 0:
        return None
    if prev_center is None:
        return max(faces, key=lambda f: f[2] * f[3])

    px, py = prev_center

    def score(face):
        x, y, w, h = face
        cx = x + 0.5 * w
        cy = y + 0.5 * h
        dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
        return -dist + 0.05 * (w * h) ** 0.5

    return max(faces, key=score)


def run_realtime(args: argparse.Namespace) -> None:
    model_path = find_model_path(args.model_path)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise RuntimeError("Cannot load haarcascade_frontalface_default.xml")

    cap, used_id, used_backend, tried = open_camera(
        args.camera_id, args.camera_backend, max_probe=args.max_camera_probe
    )
    if cap is None:
        tried_text = ", ".join([f"(id={cid},backend={b})" for cid, b in tried]) if tried else "none"
        raise RuntimeError(
            f"Cannot open camera. Requested camera_id={args.camera_id}, backend={args.camera_backend}. "
            f"Tried: {tried_text}"
        )

    print(f"Model: {model_path}")
    print(f"Opened camera: id={used_id}, backend={used_backend}")
    print("Press 'q' to quit.")

    history = collections.deque(maxlen=args.smoothing_window)
    prev_center = None
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame_idx % args.detect_every_n_frames == 0:
            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=args.min_neighbors,
                minSize=(args.min_face_size, args.min_face_size),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
        else:
            faces = []

        face = choose_primary_face(faces, prev_center)
        if face is not None:
            x, y, w, h = face
            prev_center = (x + 0.5 * w, y + 0.5 * h)

            pad = args.padding
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(gray.shape[1], x + w + pad)
            y2 = min(gray.shape[0], y + h + pad)

            roi = gray[y1:y2, x1:x2]
            if roi.size > 0:
                model_input = preprocess_gray_face(roi)
                logits = session.run([output_name], {input_name: model_input})[0][0]
                probs = softmax(logits)
                idx = int(np.argmax(probs))
                conf = float(probs[idx])
                raw_emotion = EMOTION_LABELS[idx]

                history.append(raw_emotion)
                smooth_emotion = collections.Counter(history).most_common(1)[0][0]

                cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 180, 255), 2)
                cv2.putText(
                    frame,
                    f"{smooth_emotion}: {conf:.2f}",
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (50, 220, 50),
                    2,
                )
        else:
            history.clear()

        cv2.imshow("ONNX Realtime Emotion", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Realtime face emotion recognition (ONNX)")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument(
        "--camera-backend",
        type=str,
        default="auto",
        choices=["auto", "dshow", "msmf", "any"],
    )
    parser.add_argument("--max-camera-probe", type=int, default=10)
    parser.add_argument("--detect-every-n-frames", type=int, default=2)
    parser.add_argument("--min-neighbors", type=int, default=5)
    parser.add_argument("--min-face-size", type=int, default=40)
    parser.add_argument("--padding", type=int, default=10)
    parser.add_argument("--smoothing-window", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_realtime(args)


if __name__ == "__main__":
    main()
