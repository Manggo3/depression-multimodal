import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def save_records(records, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if save_path.suffix.lower() == ".json":
        payload = {"num_frames": len(records), "records": records}
        save_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    if save_path.suffix.lower() == ".npy":
        seq = np.array([r["landmarks_norm"] for r in records], dtype=np.float32)  # [T, 33, 4]
        np.save(str(save_path), seq)
        return
    raise ValueError("Unsupported save extension. Use .json or .npy")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Realtime MediaPipe pose keypoint demo.")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument(
        "--camera-backend",
        type=str,
        default="auto",
        choices=["auto", "dshow", "msmf", "any"],
        help="Camera backend on Windows.",
    )
    parser.add_argument("--model-complexity", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means run until press q.")
    parser.add_argument("--save-path", type=str, default="")
    parser.add_argument("--no-window", action="store_true", help="Disable display window.")
    parser.add_argument("--warmup-reads", type=int, default=10, help="Number of warmup reads before main loop.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import mediapipe as mp
    except ImportError as e:
        raise RuntimeError("MediaPipe is not installed. Run: pip install mediapipe") from e

    backend_map = {
        "auto": cv2.CAP_ANY,
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
        "any": cv2.CAP_ANY,
    }
    cap = cv2.VideoCapture(args.camera_id, backend_map[args.camera_backend])
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera: {args.camera_id}")
    print(f"Camera opened: id={args.camera_id}, backend={args.camera_backend}")

    # Warm up camera buffers to avoid immediate empty-frame exits.
    warm_ok = False
    for _ in range(max(1, args.warmup_reads)):
        ok, _ = cap.read()
        if ok:
            warm_ok = True
            break
        time.sleep(0.05)
    if not warm_ok:
        cap.release()
        raise RuntimeError(
            "Camera opened but cannot read frames. Try another --camera-id, "
            "close other apps using the camera, or check camera permissions."
        )

    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    print("Initializing MediaPipe Pose...")
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=args.model_complexity,
        enable_segmentation=False,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    print("MediaPipe Pose initialized.")

    records = []
    frame_count = 0
    t0 = time.time()
    print("Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Warning: failed to read frame, stopping.")
            break

        frame_count += 1
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            result = pose.process(rgb)
        except Exception as e:
            print(f"Error in pose.process: {e}")
            break

        landmarks_norm = np.zeros((33, 4), dtype=np.float32)  # x,y,z,visibility
        landmarks_px = np.zeros((33, 2), dtype=np.float32)
        if result.pose_landmarks is not None:
            for i, lm in enumerate(result.pose_landmarks.landmark):
                landmarks_norm[i, 0] = lm.x
                landmarks_norm[i, 1] = lm.y
                landmarks_norm[i, 2] = lm.z
                landmarks_norm[i, 3] = lm.visibility
                landmarks_px[i, 0] = lm.x * w
                landmarks_px[i, 1] = lm.y * h

            if not args.no_window:
                mp_draw.draw_landmarks(
                    frame,
                    result.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                )

        records.append(
            {
                "frame_id": frame_count,
                "timestamp_s": time.time() - t0,
                "landmarks_norm": landmarks_norm.tolist(),
                "landmarks_px": landmarks_px.tolist(),
            }
        )

        if not args.no_window:
            fps = frame_count / max(time.time() - t0, 1e-6)
            cv2.putText(frame, f"Frames: {frame_count}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 240, 30), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 240, 30), 2)
            try:
                cv2.imshow("MediaPipe Pose Demo", frame)
            except cv2.error as e:
                print(f"cv2.imshow failed: {e}")
                print("Try running with --no-window to verify camera+mediapipe pipeline.")
                break
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if args.max_frames > 0 and frame_count >= args.max_frames:
            break

    cap.release()
    cv2.destroyAllWindows()
    pose.close()

    if args.save_path.strip():
        save_path = Path(args.save_path)
        save_records(records, save_path)
        print(f"Saved {len(records)} frames to: {save_path.resolve()}")
    else:
        print(f"Captured {len(records)} frames.")
    print("Program finished.")


if __name__ == "__main__":
    main()
