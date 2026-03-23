import argparse
import time
from pathlib import Path

import cv2


def build_pose_estimator():
    try:
        import mediapipe as mp
    except ImportError as e:
        raise RuntimeError("Please install mediapipe first: pip install mediapipe==0.10.14") from e

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp, pose


def draw_pose(mp, frame, result):
    if result.pose_landmarks is not None:
        mp.solutions.drawing_utils.draw_landmarks(
            frame,
            result.pose_landmarks,
            mp.solutions.pose.POSE_CONNECTIONS,
        )
    return frame


def infer_on_frame(mp, pose, frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    t0 = time.perf_counter()
    result = pose.process(rgb)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    valid_kpts = 0
    if result.pose_landmarks is not None:
        valid_kpts = len(result.pose_landmarks.landmark)

    out = frame.copy()
    out = draw_pose(mp, out, result)
    cv2.putText(
        out,
        f"MediaPipe Pose | infer={infer_ms:.1f}ms | kpts={valid_kpts}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (50, 220, 50),
        2,
    )
    return out, infer_ms, valid_kpts


def run_realtime(args):
    mp, pose = build_pose_estimator()

    backend_map = {
        "auto": cv2.CAP_ANY,
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
        "any": cv2.CAP_ANY,
    }
    cap = cv2.VideoCapture(args.camera_id, backend_map[args.camera_backend])
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera: id={args.camera_id}, backend={args.camera_backend}")

    print(f"Realtime mode: camera_id={args.camera_id}, backend={args.camera_backend}")
    print("Press 'q' to quit.")

    infer_times = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        out, infer_ms, valid_kpts = infer_on_frame(mp, pose, frame)
        infer_times.append(infer_ms)

        if args.show:
            cv2.imshow("MediaPipe Pose Realtime", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if args.print_every > 0 and len(infer_times) % args.print_every == 0:
            avg_ms = sum(infer_times[-args.print_every:]) / args.print_every
            print(f"frame={len(infer_times)} infer_ms={infer_ms:.1f} avg_ms={avg_ms:.1f} kpts={valid_kpts}")

    cap.release()
    pose.close()
    if args.show:
        cv2.destroyAllWindows()


def run_image_file(args, file_path: Path):
    mp, pose = build_pose_estimator()

    img = cv2.imread(str(file_path))
    if img is None:
        raise RuntimeError(f"Cannot read image: {file_path}")

    out, infer_ms, valid_kpts = infer_on_frame(mp, pose, img)
    print(f"Image mode: {file_path}")
    print(f"infer_ms={infer_ms:.1f}, valid_keypoints={valid_kpts}")

    if args.save_path:
        save_path = Path(args.save_path).expanduser().resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), out)
        print(f"Saved: {save_path}")

    if args.show:
        cv2.imshow("MediaPipe Pose Image", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    pose.close()


def run_video_file(args, file_path: Path):
    mp, pose = build_pose_estimator()

    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {file_path}")

    writer = None
    if args.save_path:
        save_path = Path(args.save_path).expanduser().resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 1e-6:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_path), fourcc, fps, (width, height))

    print(f"Video mode: {file_path}")
    print("Press 'q' to quit preview.")

    count = 0
    infer_times = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        count += 1

        out, infer_ms, valid_kpts = infer_on_frame(mp, pose, frame)
        infer_times.append(infer_ms)

        if writer is not None:
            writer.write(out)

        if args.show:
            cv2.imshow("MediaPipe Pose Video", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if args.print_every > 0 and count % args.print_every == 0:
            avg_ms = sum(infer_times[-args.print_every:]) / args.print_every
            print(f"frame={count} infer_ms={infer_ms:.1f} avg_ms={avg_ms:.1f} kpts={valid_kpts}")

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved: {Path(args.save_path).expanduser().resolve()}")
    pose.close()
    if args.show:
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser("MediaPipe Pose (realtime + local file)")
    parser.add_argument("--input-path", type=str, default="", help="Local image/video path")
    parser.add_argument("--save-path", type=str, default="", help="Optional output path (image/video)")

    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument(
        "--camera-backend",
        type=str,
        default="auto",
        choices=["auto", "dshow", "msmf", "any"],
    )

    parser.add_argument("--show", action="store_true", help="Show visualization window")
    parser.add_argument("--print-every", type=int, default=30)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.input_path.strip():
        fp = Path(args.input_path).expanduser().resolve()
        if not fp.exists():
            raise FileNotFoundError(f"Input file not found: {fp}")
        ext = fp.suffix.lower()
        if ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            run_image_file(args, fp)
        elif ext in {".mp4", ".avi", ".mov", ".mkv", ".wmv"}:
            run_video_file(args, fp)
        else:
            raise RuntimeError("--input-path must be image/video file")
    else:
        run_realtime(args)


if __name__ == "__main__":
    main()
