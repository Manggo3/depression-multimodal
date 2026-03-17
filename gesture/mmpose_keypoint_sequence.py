import argparse
import json
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (0, 5), (0, 6), (5, 7), (7, 9),
    (6, 8), (8, 10), (5, 6), (5, 11),
    (6, 12), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
]


class MMPoseSequenceExtractor:
    def __init__(self, num_joints: int, pose_model: str, det_model: str) -> None:
        self.num_joints = num_joints
        self.records = []

        try:
            from mmpose.apis import MMPoseInferencer
        except ImportError as e:
            raise RuntimeError(
                "MMPose is not installed. Please install mmpose/mmcv/mmengine first."
            ) from e

        self.inferencer = MMPoseInferencer(pose2d=pose_model, det_model=det_model)

    def infer_pose(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        result_iter = self.inferencer(frame, show=False, return_vis=False)
        result = next(result_iter)
        preds = result.get("predictions", [])
        if len(preds) == 0:
            return (
                np.zeros((self.num_joints, 2), dtype=np.float32),
                np.zeros((self.num_joints,), dtype=np.float32),
            )

        persons = preds[0] if isinstance(preds[0], list) else preds
        if len(persons) == 0:
            return (
                np.zeros((self.num_joints, 2), dtype=np.float32),
                np.zeros((self.num_joints,), dtype=np.float32),
            )

        best = max(persons, key=lambda p: float(np.mean(p.get("keypoint_scores", [0.0]))))
        keypoints = np.array(best["keypoints"], dtype=np.float32)[: self.num_joints, :2]
        scores = np.array(best["keypoint_scores"], dtype=np.float32)[: self.num_joints]
        return keypoints, scores

    def make_feature(self, keypoints: np.ndarray, scores: np.ndarray, w: int, h: int) -> np.ndarray:
        feat = np.zeros((self.num_joints, 3), dtype=np.float32)
        feat[:, 0] = keypoints[:, 0] / max(w, 1)
        feat[:, 1] = keypoints[:, 1] / max(h, 1)
        feat[:, 2] = scores
        return feat

    def push_record(
        self,
        frame_id: int,
        timestamp_s: float,
        keypoints: np.ndarray,
        scores: np.ndarray,
        feat: np.ndarray,
    ) -> None:
        self.records.append(
            {
                "frame_id": frame_id,
                "timestamp_s": timestamp_s,
                "keypoints_xy": keypoints.tolist(),
                "keypoint_scores": scores.tolist(),
                "feature_norm_xy_score": feat.tolist(),
            }
        )


def draw_pose(frame: np.ndarray, keypoints: np.ndarray, scores: np.ndarray, score_thr: float) -> None:
    for i, j in EDGES:
        if i < len(scores) and j < len(scores) and scores[i] > score_thr and scores[j] > score_thr:
            p1 = (int(keypoints[i, 0]), int(keypoints[i, 1]))
            p2 = (int(keypoints[j, 0]), int(keypoints[j, 1]))
            cv2.line(frame, p1, p2, (255, 180, 0), 2)

    for i in range(len(keypoints)):
        if scores[i] > score_thr:
            p = (int(keypoints[i, 0]), int(keypoints[i, 1]))
            cv2.circle(frame, p, 3, (0, 255, 0), -1)


def save_records(records, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if save_path.suffix.lower() == ".json":
        payload = {"num_frames": len(records), "records": records}
        save_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    if save_path.suffix.lower() == ".npy":
        # [T, V, 3] normalized (x, y, score)
        seq = np.array([r["feature_norm_xy_score"] for r in records], dtype=np.float32)
        np.save(str(save_path), seq)
        return

    raise ValueError("Unsupported save extension. Use .json or .npy")


def run(args: argparse.Namespace) -> None:
    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera: {args.camera_id}")

    engine = MMPoseSequenceExtractor(
        num_joints=args.num_joints,
        pose_model=args.pose_model,
        det_model=args.det_model,
    )

    frame_count = 0
    t0 = time.time()
    fps = 0.0
    print("Press 'q' to quit and save.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_count += 1
        ts = time.time() - t0

        keypoints, scores = engine.infer_pose(frame)
        h, w = frame.shape[:2]
        feat = engine.make_feature(keypoints, scores, w, h)
        engine.push_record(frame_count, ts, keypoints, scores, feat)

        if args.show:
            dt = max(time.time() - t0, 1e-6)
            fps = frame_count / dt
            draw_pose(frame, keypoints, scores, score_thr=args.score_thr)
            cv2.putText(frame, f"Frames: {frame_count}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 240, 30), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 240, 30), 2)
            cv2.imshow("MMPose Keypoint Sequence", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if args.max_frames > 0 and frame_count >= args.max_frames:
            break

    cap.release()
    cv2.destroyAllWindows()

    save_path = Path(args.save_path)
    save_records(engine.records, save_path)
    print(f"Saved {len(engine.records)} frames to: {save_path.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Capture keypoint sequences from webcam using MMPose.")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--num-joints", type=int, default=17)
    parser.add_argument("--pose-model", type=str, default="rtmpose-m_8xb256-420e_coco-256x192")
    parser.add_argument("--det-model", type=str, default="rtmdet_m_8xb32-300e_coco")
    parser.add_argument("--score-thr", type=float, default=0.2)
    parser.add_argument("--show", action="store_true", help="Show realtime skeleton window.")
    parser.add_argument("--max-frames", type=int, default=0, help="0 means unlimited until you press q.")
    parser.add_argument("--save-path", type=str, default="gesture/output/keypoints_seq.npy")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
