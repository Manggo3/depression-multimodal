import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np


KEEP_LABELS_4CLASS = {"ang", "sad", "neu", "hap", "exc"}
ROOT_FALLBACK = Path("datasets/iemocap/raw/Session5/dialog/avi/DivX")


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


def map_label_4class(label: str) -> Optional[str]:
    if label == "exc":
        return "hap"
    if label in {"ang", "sad", "neu", "hap"}:
        return label
    return None


def parse_dialog_name(utt_id: str) -> str:
    parts = utt_id.split("_")
    if len(parts) < 2:
        return utt_id
    return parts[0] + "_" + parts[1]


def resolve_video_path(raw_path: str, utt_id: str) -> Optional[Path]:
    p = Path(raw_path)
    if p.exists():
        return p

    dialog_name = parse_dialog_name(utt_id)
    fallback = ROOT_FALLBACK / f"{dialog_name}.avi"
    if fallback.exists():
        return fallback.resolve()
    return None


def iter_manifest_rows(manifest_csv: Path) -> Iterable[Dict[str, str]]:
    with open(manifest_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row


def extract_clip_sequence(
    mp,
    pose,
    video_path: Path,
    start_time: float,
    end_time: float,
    target_fps: float,
    max_frames: int,
) -> Tuple[np.ndarray, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 1e-6:
        src_fps = 25.0

    start_frame = max(0, int(round(start_time * src_fps)))
    end_frame = max(start_frame + 1, int(round(end_time * src_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    stride = max(1, int(round(src_fps / max(target_fps, 1e-6))))
    current_frame = start_frame

    seq: List[np.ndarray] = []
    while current_frame < end_frame and len(seq) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        if (current_frame - start_frame) % stride == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)
            one = np.zeros((33, 4), dtype=np.float32)
            if result.pose_landmarks is not None:
                for i, lm in enumerate(result.pose_landmarks.landmark):
                    one[i, 0] = lm.x
                    one[i, 1] = lm.y
                    one[i, 2] = lm.z
                    one[i, 3] = lm.visibility
            seq.append(one)
        current_frame += 1

    cap.release()
    if not seq:
        return np.zeros((0, 33, 4), dtype=np.float32), src_fps
    return np.stack(seq, axis=0), src_fps


def process_manifest(
    manifest_csv: Path,
    out_dir: Path,
    mode: str,
    target_fps: float,
    max_frames: int,
    max_samples: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_dir = out_dir / "skeleton_npz"
    seq_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "skeleton_manifest.csv"

    mp, pose = build_pose_estimator()
    rows_out: List[Dict[str, str]] = []

    fieldnames = [
        "utt_id",
        "dialog",
        "speaker",
        "video_path",
        "start_time",
        "end_time",
        "label_raw",
        "label",
        "num_frames",
        "src_fps",
        "seq_path",
    ]

    seen_utt = set()
    if out_csv.exists():
        try:
            with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    rows_out.append(r)
                    seen_utt.add(r.get("utt_id", ""))
            print(f"[INFO] resume enabled, loaded existing rows={len(rows_out)}")
        except Exception:
            print("[WARN] failed to read existing manifest, will overwrite on next flush")
            rows_out = []
            seen_utt = set()

    def flush_manifest():
        with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows_out)

    count = 0
    kept = 0
    try:
        for row in iter_manifest_rows(manifest_csv):
            count += 1
            if 0 < max_samples < count:
                break

            utt_id = row["utt_id"].strip()
            if utt_id in seen_utt:
                continue

            raw_label = row["label"].strip()
            if mode == "4class":
                if raw_label not in KEEP_LABELS_4CLASS:
                    continue
                label = map_label_4class(raw_label)
                if label is None:
                    continue
            else:
                label = raw_label

            video_path = resolve_video_path(row["avi_path"], utt_id)
            if video_path is None:
                print(f"[WARN] video missing: utt_id={utt_id}")
                continue

            try:
                start_time = float(row["start_time"])
                end_time = float(row["end_time"])
            except (ValueError, KeyError):
                print(f"[WARN] bad time range: utt_id={utt_id}")
                continue
            if end_time <= start_time:
                print(f"[WARN] invalid time range: utt_id={utt_id}")
                continue

            try:
                seq, src_fps = extract_clip_sequence(
                    mp=mp,
                    pose=pose,
                    video_path=video_path,
                    start_time=start_time,
                    end_time=end_time,
                    target_fps=target_fps,
                    max_frames=max_frames,
                )
            except Exception as e:
                print(f"[WARN] extract failed: utt_id={utt_id}, err={e}")
                continue

            if seq.shape[0] == 0:
                print(f"[WARN] empty sequence: utt_id={utt_id}")
                continue

            dialog = parse_dialog_name(utt_id)
            speaker = utt_id.split("_")[0][-1] if "_" in utt_id else "U"
            out_npz = seq_dir / f"{utt_id}.npz"
            np.savez_compressed(out_npz, keypoints=seq)
            kept += 1

            rows_out.append(
                {
                    "utt_id": utt_id,
                    "dialog": dialog,
                    "speaker": speaker,
                    "video_path": str(video_path),
                    "start_time": f"{start_time:.4f}",
                    "end_time": f"{end_time:.4f}",
                    "label_raw": raw_label,
                    "label": label,
                    "num_frames": str(int(seq.shape[0])),
                    "src_fps": f"{src_fps:.3f}",
                    "seq_path": str(out_npz.resolve()),
                }
            )
            seen_utt.add(utt_id)

            if kept % 50 == 0:
                flush_manifest()
                print(f"[INFO] processed={count}, kept={kept}, flushed_rows={len(rows_out)}")
    except KeyboardInterrupt:
        print("[WARN] interrupted by user, flushing partial manifest...")
    finally:
        pose.close()
        flush_manifest()

    print(f"[DONE] new_kept={kept}, total_rows={len(rows_out)}, out_csv={out_csv.resolve()}")
    return out_csv


def parse_args():
    parser = argparse.ArgumentParser("Extract skeleton sequences from video manifest")
    parser.add_argument(
        "--manifest-csv",
        type=str,
        default="datasets/iemocap/manifests/video_session5.csv",
        help="Input video manifest csv",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="experiments/pose/session5_skeleton",
        help="Output directory",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="4class",
        choices=["4class", "6class"],
        help="Label mode",
    )
    parser.add_argument("--target-fps", type=float, default=15.0)
    parser.add_argument("--max-frames", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=-1, help="For debug, -1 for all")
    return parser.parse_args()


def main():
    args = parse_args()
    process_manifest(
        manifest_csv=Path(args.manifest_csv).expanduser().resolve(),
        out_dir=Path(args.out_dir).expanduser().resolve(),
        mode=args.mode,
        target_fps=args.target_fps,
        max_frames=args.max_frames,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
