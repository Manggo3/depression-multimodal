import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class BenchmarkResult:
    backend_name: str
    status: str
    error: str
    num_frames: int
    num_joints: int
    total_infer_seconds: float
    avg_infer_seconds_per_frame: float
    avg_fps: float
    missing_keypoint_ratio: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Benchmark pose keypoint models on the same frame set.")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument(
        "--camera-backend",
        type=str,
        default="auto",
        choices=["auto", "dshow", "msmf", "any"],
    )
    parser.add_argument("--video-path", type=str, default="", help="Optional video file. If set, camera is ignored.")
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--warmup-reads", type=int, default=10)
    parser.add_argument("--mediapipe-visibility-thr", type=float, default=0.2)
    parser.add_argument("--mmpose-score-thr", type=float, default=0.2)
    parser.add_argument("--pose-model", type=str, default="rtmpose-m_8xb256-420e_coco-256x192")
    parser.add_argument("--det-model", type=str, default="rtmdet_m_8xb32-300e_coco")
    parser.add_argument("--out-dir", type=str, default="experiments/pose/benchmark")
    return parser.parse_args()


def open_video_capture(args: argparse.Namespace):
    if args.video_path.strip():
        cap = cv2.VideoCapture(args.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {args.video_path}")
        return cap, "video"

    backend_map = {
        "auto": cv2.CAP_ANY,
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
        "any": cv2.CAP_ANY,
    }
    cap = cv2.VideoCapture(args.camera_id, backend_map[args.camera_backend])
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera: id={args.camera_id}, backend={args.camera_backend}")
    return cap, "camera"


def collect_frames(args: argparse.Namespace) -> List[np.ndarray]:
    cap, source_type = open_video_capture(args)
    frames: List[np.ndarray] = []

    if source_type == "camera":
        for _ in range(max(1, args.warmup_reads)):
            ok, _ = cap.read()
            if ok:
                break
            time.sleep(0.05)

    while len(frames) < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame.copy())

    cap.release()
    if len(frames) == 0:
        raise RuntimeError("No frames collected. Check camera/video source.")
    return frames


def benchmark_mediapipe(
    frames: List[np.ndarray],
    visibility_thr: float,
) -> Tuple[BenchmarkResult, List[Dict[str, object]]]:
    try:
        import mediapipe as mp
    except ImportError as e:
        return (
            BenchmarkResult("mediapipe_pose", "failed", f"import_failed: {e}", 0, 33, 0.0, 0.0, 0.0, 1.0),
            [],
        )

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    num_joints = 33
    details: List[Dict[str, object]] = []
    total_infer_seconds = 0.0
    missing_points = 0
    total_points = 0

    for i, frame in enumerate(frames, start=1):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        result = pose.process(rgb)
        infer_t = time.perf_counter() - t0
        total_infer_seconds += infer_t

        if result.pose_landmarks is None:
            missing = num_joints
            valid = 0
        else:
            vis = [lm.visibility for lm in result.pose_landmarks.landmark]
            valid = int(np.sum(np.array(vis) > visibility_thr))
            missing = num_joints - valid

        missing_points += missing
        total_points += num_joints

        details.append(
            {
                "frame_id": i,
                "infer_seconds": round(infer_t, 6),
                "valid_keypoints": valid,
                "missing_keypoints": missing,
            }
        )

    pose.close()
    n = len(frames)
    avg_infer = total_infer_seconds / max(n, 1)
    fps = n / max(total_infer_seconds, 1e-6)
    missing_ratio = missing_points / max(total_points, 1)
    result = BenchmarkResult(
        backend_name="mediapipe_pose",
        status="ok",
        error="",
        num_frames=n,
        num_joints=num_joints,
        total_infer_seconds=total_infer_seconds,
        avg_infer_seconds_per_frame=avg_infer,
        avg_fps=fps,
        missing_keypoint_ratio=missing_ratio,
    )
    return result, details


def benchmark_mmpose(
    frames: List[np.ndarray],
    pose_model: str,
    det_model: str,
    score_thr: float,
) -> Tuple[BenchmarkResult, List[Dict[str, object]]]:
    try:
        from mmpose.apis import MMPoseInferencer
    except ImportError as e:
        return (
            BenchmarkResult("mmpose", "failed", f"import_failed: {e}", 0, 17, 0.0, 0.0, 0.0, 1.0),
            [],
        )

    inferencer = MMPoseInferencer(pose2d=pose_model, det_model=det_model)
    num_joints = 17
    details: List[Dict[str, object]] = []
    total_infer_seconds = 0.0
    missing_points = 0
    total_points = 0

    for i, frame in enumerate(frames, start=1):
        t0 = time.perf_counter()
        result_iter = inferencer(frame, show=False, return_vis=False)
        result = next(result_iter)
        infer_t = time.perf_counter() - t0
        total_infer_seconds += infer_t

        preds = result.get("predictions", [])
        if len(preds) == 0:
            valid = 0
        else:
            persons = preds[0] if isinstance(preds[0], list) else preds
            if len(persons) == 0:
                valid = 0
            else:
                best = max(persons, key=lambda p: float(np.mean(p.get("keypoint_scores", [0.0]))))
                scores = np.array(best["keypoint_scores"], dtype=np.float32)[:num_joints]
                valid = int(np.sum(scores > score_thr))

        missing = num_joints - valid
        missing_points += missing
        total_points += num_joints
        details.append(
            {
                "frame_id": i,
                "infer_seconds": round(infer_t, 6),
                "valid_keypoints": valid,
                "missing_keypoints": missing,
            }
        )

    n = len(frames)
    avg_infer = total_infer_seconds / max(n, 1)
    fps = n / max(total_infer_seconds, 1e-6)
    missing_ratio = missing_points / max(total_points, 1)
    result = BenchmarkResult(
        backend_name="mmpose",
        status="ok",
        error="",
        num_frames=n,
        num_joints=num_joints,
        total_infer_seconds=total_infer_seconds,
        avg_infer_seconds_per_frame=avg_infer,
        avg_fps=fps,
        missing_keypoint_ratio=missing_ratio,
    )
    return result, details


def write_outputs(
    out_dir: Path,
    summary: List[BenchmarkResult],
    details: Dict[str, List[Dict[str, object]]],
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "pose_benchmark_summary.csv"
    details_json = out_dir / "pose_benchmark_details.json"

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "backend_name",
                "status",
                "error",
                "num_frames",
                "num_joints",
                "total_infer_seconds",
                "avg_infer_seconds_per_frame",
                "avg_fps",
                "missing_keypoint_ratio",
            ],
        )
        writer.writeheader()
        for r in summary:
            writer.writerow(
                {
                    "backend_name": r.backend_name,
                    "status": r.status,
                    "error": r.error,
                    "num_frames": r.num_frames,
                    "num_joints": r.num_joints,
                    "total_infer_seconds": round(r.total_infer_seconds, 6),
                    "avg_infer_seconds_per_frame": round(r.avg_infer_seconds_per_frame, 6),
                    "avg_fps": round(r.avg_fps, 4),
                    "missing_keypoint_ratio": round(r.missing_keypoint_ratio, 6),
                }
            )

    payload = {
        "summary": [
            {
                "backend_name": r.backend_name,
                "status": r.status,
                "error": r.error,
                "num_frames": r.num_frames,
                "num_joints": r.num_joints,
                "total_infer_seconds": r.total_infer_seconds,
                "avg_infer_seconds_per_frame": r.avg_infer_seconds_per_frame,
                "avg_fps": r.avg_fps,
                "missing_keypoint_ratio": r.missing_keypoint_ratio,
            }
            for r in summary
        ],
        "details": details,
    }
    details_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_csv, details_json


def main() -> None:
    args = parse_args()
    print("Collecting shared frames for fair benchmark...")
    frames = collect_frames(args)
    print(f"Collected {len(frames)} frames.")

    summary_results: List[BenchmarkResult] = []
    details: Dict[str, List[Dict[str, object]]] = {}

    print("Benchmarking MediaPipe Pose...")
    mp_result, mp_details = benchmark_mediapipe(frames, args.mediapipe_visibility_thr)
    summary_results.append(mp_result)
    details["mediapipe_pose"] = mp_details
    print(
        f"  status={mp_result.status}, fps={mp_result.avg_fps:.2f}, "
        f"missing_ratio={mp_result.missing_keypoint_ratio:.4f}"
    )

    print("Benchmarking MMPose...")
    mmp_result, mmp_details = benchmark_mmpose(frames, args.pose_model, args.det_model, args.mmpose_score_thr)
    summary_results.append(mmp_result)
    details["mmpose"] = mmp_details
    print(
        f"  status={mmp_result.status}, fps={mmp_result.avg_fps:.2f}, "
        f"missing_ratio={mmp_result.missing_keypoint_ratio:.4f}"
    )

    summary_csv, details_json = write_outputs(Path(args.out_dir), summary_results, details)
    print(f"Saved summary: {summary_csv.resolve()}")
    print(f"Saved details: {details_json.resolve()}")


if __name__ == "__main__":
    main()
