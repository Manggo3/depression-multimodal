"""Build EmotionTalk pose manifest and extract skeleton sequences.

Supports multiprocessing for faster extraction.

Usage:
    python scripts/data/build_emotiontalk_pose_manifest.py \
        --manifest-csv datasets/emotiontalk/manifests/emotiontalk_audio_master.csv \
        --video-root datasets/emotiontalk/raw/EmotionTalk_HF/Multimodal/Multimodal/mp4 \
        --out-dir experiments/pose/data/emotiontalk_skeleton \
        --mode 4class --target-fps 15 --max-frames 256 --workers 4
"""
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


LABEL_MAP_4CLASS = {
    "angry": "ang", "sad": "sad", "neutral": "neu", "happy": "hap",
    "disgust": None, "fear": None, "surprise": None, "surprised": None,
}


def utt_id_to_video_path(utt_id: str, video_root: Path) -> Optional[Path]:
    parts = utt_id.split("_")
    if len(parts) < 4:
        return None
    group = parts[0]
    sub1 = f"{group}_{parts[1]}"
    sub2 = f"{sub1}_{parts[2]}"
    video_path = video_root / group / sub1 / sub2 / f"{utt_id}.mp4"
    if video_path.exists():
        return video_path
    return None


def extract_one(args_tuple) -> Optional[dict]:
    """Extract pose from a single video. Called in worker process."""
    utt_id, label_raw, label, split, video_root_str, target_fps, max_frames, seq_dir_str = args_tuple

    video_root = Path(video_root_str)
    seq_dir = Path(seq_dir_str)

    video_path = utt_id_to_video_path(utt_id, video_root)
    if video_path is None:
        return None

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
        src_fps = 25.0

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
        "dialog": "_".join(utt_id.split("_")[:2]),
        "speaker": "",
        "seq_path": str(npz_path),
        "label_raw": label_raw,
        "label": label,
        "num_frames": seq_array.shape[0],
        "src_fps": src_fps,
        "split": split,
        "dataset": "emotiontalk",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--video-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mode", default="4class", choices=["4class", "7class"])
    parser.add_argument("--target-fps", type=float, default=15.0)
    parser.add_argument("--max-frames", type=int, default=256)
    parser.add_argument("--split", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_dir = out_dir / "skeleton_npz"
    seq_dir.mkdir(exist_ok=True)

    video_root = Path(args.video_root)

    # Load manifest
    with open(args.manifest_csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    print(f"Loaded {len(rows)} rows")

    if args.split:
        rows = [r for r in rows if r.get("split") == args.split]
        print(f"Filtered to {len(rows)} (split={args.split})")

    if args.limit:
        rows = rows[:args.limit]

    # Build task list
    tasks = []
    for row in rows:
        utt_id = row["utt_id"]
        label_raw = row.get("label_raw", row.get("label_eval", ""))
        if args.mode == "4class":
            label = LABEL_MAP_4CLASS.get(label_raw)
            if label is None:
                continue
        else:
            label = label_raw
        tasks.append((
            utt_id, label_raw, label, row.get("split", ""),
            str(video_root), args.target_fps, args.max_frames, str(seq_dir),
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
            if (i + 1) % 500 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta = (len(tasks) - i - 1) / rate / 60
                print(f"  [{i+1}/{len(tasks)}] {elapsed:.0f}s, {rate:.1f} it/s, ETA {eta:.1f}min")
    else:
        with Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(extract_one, tasks)):
                if r:
                    results.append(r)
                if (i + 1) % 500 == 0:
                    elapsed = time.time() - t0
                    rate = (i + 1) / elapsed
                    eta = (len(tasks) - i - 1) / rate / 60
                    print(f"  [{i+1}/{len(tasks)}] {elapsed:.0f}s, {rate:.1f} it/s, ETA {eta:.1f}min")

    elapsed = time.time() - t0

    # Save manifest
    out_csv = out_dir / "skeleton_manifest.csv"
    fieldnames = ["utt_id", "dialog", "speaker", "seq_path", "label_raw", "label",
                  "num_frames", "src_fps", "split", "dataset"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Stats
    from collections import Counter
    label_counts = Counter(r["label"] for r in results)
    split_counts = Counter(r["split"] for r in results)

    print(f"\nDone! ({elapsed:.0f}s)")
    print(f"  Success: {len(results)}")
    print(f"  Labels: {dict(label_counts)}")
    print(f"  Splits: {dict(split_counts)}")
    print(f"  Manifest: {out_csv}")


if __name__ == "__main__":
    main()
