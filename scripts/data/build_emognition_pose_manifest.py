"""Extract pose from Emognition upper-body videos.

Videos are at: d:/LQ/pythonProject/大论文/datasets/Emognition_dataset/uper_body/
Naming: {subject_id}_{emotion}.mp4

Usage:
    python scripts/data/build_emognition_pose_manifest.py \
        --video-dir "d:/LQ/pythonProject/大论文/datasets/Emognition_dataset/uper_body" \
        --out-dir experiments/pose/data/emognition_skeleton \
        --mode 4class --target-fps 15 --max-frames 256 --workers 4
"""
import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# 10 emotions → 4-class mapping
LABEL_MAP_4CLASS = {
    "anger": "ang",
    "sadness": "sad",
    "neutral": "neu",
    "amusement": "hap",
    "enthusiasm": "hap",
    "liking": "hap",
    # Filtered out:
    "disgust": None,
    "fear": None,
    "awe": None,
    "surprise": None,
}


def extract_one(args_tuple) -> Optional[dict]:
    """Extract pose from a single video. Called in worker process."""
    video_path_str, utt_id, label_raw, label, target_fps, max_frames, seq_dir_str = args_tuple

    video_path = Path(video_path_str)
    seq_dir = Path(seq_dir_str)

    import mediapipe as mp
    mp_pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        mp_pose.close()
        return None

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 1e-6:
        src_fps = 30.0

    stride = max(1, int(round(src_fps / max(target_fps, 1e-6))))
    frame_idx = 0
    seq = []

    while len(seq) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = mp_pose.process(rgb)
            one = np.zeros((33, 4), dtype=np.float32)
            if result.pose_landmarks is not None:
                for i, lm in enumerate(result.pose_landmarks.landmark):
                    one[i] = [lm.x, lm.y, lm.z, lm.visibility]
            seq.append(one)
        frame_idx += 1

    cap.release()
    mp_pose.close()

    if not seq:
        return None

    seq_array = np.stack(seq)
    npz_path = seq_dir / f"{utt_id}.npz"
    np.savez_compressed(npz_path, keypoints=seq_array)

    return {
        "utt_id": utt_id,
        "subject": utt_id.split("_")[0],
        "seq_path": str(npz_path),
        "label_raw": label_raw,
        "label": label,
        "num_frames": seq_array.shape[0],
        "src_fps": src_fps,
        "dataset": "emognition",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mode", default="4class", choices=["4class", "7class"])
    parser.add_argument("--target-fps", type=float, default=15.0)
    parser.add_argument("--max-frames", type=int, default=256)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_dir = out_dir / "skeleton_npz"
    seq_dir.mkdir(exist_ok=True)

    video_dir = Path(args.video_dir)
    videos = sorted(video_dir.glob("*.mp4"))
    print(f"Found {len(videos)} videos in {video_dir}")

    # Build tasks
    tasks = []
    for vpath in videos:
        stem = vpath.stem  # e.g. "22_amusement"
        parts = stem.split("_", 1)
        if len(parts) != 2:
            continue
        subject_id, emotion = parts
        label_raw = emotion.lower()

        if args.mode == "4class":
            label = LABEL_MAP_4CLASS.get(label_raw)
            if label is None:
                continue
        else:
            label = label_raw

        utt_id = f"emognition_{stem}"
        tasks.append((
            str(vpath), utt_id, label_raw, label,
            args.target_fps, args.max_frames, str(seq_dir),
        ))

    print(f"Tasks to process: {len(tasks)}")
    print(f"Workers: {args.workers}")
    t0 = time.time()

    # Process
    results = []
    if args.workers <= 1:
        for i, task in enumerate(tasks):
            r = extract_one(task)
            if r:
                results.append(r)
            if (i + 1) % 50 == 0:
                elapsed = time.time() - t0
                print(f"  [{i+1}/{len(tasks)}] {elapsed:.0f}s")
    else:
        with Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(extract_one, tasks)):
                if r:
                    results.append(r)
                if (i + 1) % 50 == 0:
                    elapsed = time.time() - t0
                    print(f"  [{i+1}/{len(tasks)}] {elapsed:.0f}s")

    elapsed = time.time() - t0

    # Save manifest
    out_csv = out_dir / "skeleton_manifest.csv"
    fieldnames = ["utt_id", "subject", "seq_path", "label_raw", "label",
                  "num_frames", "src_fps", "dataset"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Stats
    from collections import Counter
    label_counts = Counter(r["label"] for r in results)
    subject_counts = Counter(r["subject"] for r in results)

    print(f"\nDone! ({elapsed:.0f}s)")
    print(f"  Success: {len(results)}")
    print(f"  Subjects: {len(subject_counts)}")
    print(f"  Labels: {dict(label_counts)}")
    print(f"  Manifest: {out_csv}")


if __name__ == "__main__":
    main()
