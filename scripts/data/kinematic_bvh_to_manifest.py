import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


CANONICAL_LABELS_7 = {
    "ang": {"ang", "anger", "angry"},
    "sad": {"sad", "sadness"},
    "neu": {"neu", "neutral"},
    "hap": {"hap", "happy", "happiness", "joy", "joyful"},
    "fear": {"fear", "afraid", "fearful"},
    "disg": {"disg", "disgust", "disgusted"},
    "surp": {"surp", "surprise", "surprised"},
}
KEEP_LABELS_4CLASS = {"ang", "sad", "neu", "hap"}
FILENAME_COLUMNS = ("file_name", "filename", "file", "bvh", "bvh_file", "path")
LABEL_COLUMNS = ("emotion", "label", "emotion_category", "intended_emotion")
ACTOR_COLUMNS = ("actor", "actor_id", "subject", "subject_id")
TAKE_COLUMNS = ("take", "trial", "repetition", "rep")
SCENE_COLUMNS = ("scenario", "action", "walk", "sequence", "scene")


@dataclass
class JointSpec:
    name: str
    parent: Optional[int]
    offset: np.ndarray
    channels: List[str]
    channel_start: int


def canonicalize_label(text: str) -> Optional[str]:
    text = text.strip().lower()
    if not text:
        return None
    for label, aliases in CANONICAL_LABELS_7.items():
        if text in aliases:
            return label
    compact = re.sub(r"[^a-z]+", "", text)
    for label, aliases in CANONICAL_LABELS_7.items():
        if compact in {re.sub(r"[^a-z]+", "", x) for x in aliases}:
            return label
    return None


def map_label(label: str, mode: str) -> Optional[str]:
    canonical = canonicalize_label(label)
    if canonical is None:
        return None
    if mode == "4class" and canonical not in KEEP_LABELS_4CLASS:
        return None
    return canonical


def find_column(fieldnames: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lowered = {name.lower(): name for name in fieldnames}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    return None


def iter_rows(info_csv: Path) -> Iterable[Dict[str, str]]:
    with open(info_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row


def build_file_index(bvh_dir: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for path in bvh_dir.rglob("*.bvh"):
        index[path.name.lower()] = path.resolve()
        index[path.stem.lower()] = path.resolve()
    return index


def resolve_bvh_path(row: Dict[str, str], bvh_dir: Path, file_index: Dict[str, Path], filename_col: Optional[str]) -> Optional[Path]:
    candidates: List[str] = []
    if filename_col and row.get(filename_col):
        candidates.append(row[filename_col].strip())
    for value in row.values():
        value = (value or "").strip()
        if value.lower().endswith(".bvh"):
            candidates.append(value)

    for value in candidates:
        p = Path(value)
        if p.exists():
            return p.resolve()
        joined = (bvh_dir / value).resolve()
        if joined.exists():
            return joined
        hit = file_index.get(p.name.lower()) or file_index.get(p.stem.lower())
        if hit is not None:
            return hit
    return None


def infer_metadata_from_name(path: Path) -> Dict[str, str]:
    stem = path.stem.lower()
    actor_match = re.search(r"actor[_-]?(\d+)", stem)
    take_match = re.search(r"(?:take|trial|rep)[_-]?(\d+)", stem)
    scene_match = re.search(r"(?:walk|seq|scene|scenario|action)[_-]?(\d+)", stem)
    emotion = None
    for label, aliases in CANONICAL_LABELS_7.items():
        if any(alias in stem for alias in aliases):
            emotion = label
            break
    return {
        "actor": actor_match.group(1) if actor_match else "",
        "take": take_match.group(1) if take_match else "",
        "scene_id": scene_match.group(1) if scene_match else "",
        "label_raw": emotion or "",
    }


def parse_bvh(path: Path) -> Tuple[List[JointSpec], np.ndarray, float]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    joints: List[JointSpec] = []
    stack: List[int] = []
    current_joint: Optional[int] = None
    channel_cursor = 0
    frame_count = 0
    frame_time = 0.0
    motion_start = -1

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("MOTION"):
            motion_start = i + 1
            break
        if line.startswith("ROOT ") or line.startswith("JOINT "):
            name = line.split(maxsplit=1)[1].strip()
            parent = stack[-1] if stack else None
            joints.append(
                JointSpec(
                    name=name,
                    parent=parent,
                    offset=np.zeros(3, dtype=np.float32),
                    channels=[],
                    channel_start=channel_cursor,
                )
            )
            current_joint = len(joints) - 1
            i += 1
            continue
        if line.startswith("End Site"):
            current_joint = None
            i += 1
            continue
        if line == "{":
            if current_joint is not None:
                stack.append(current_joint)
            i += 1
            continue
        if line == "}":
            if stack:
                stack.pop()
            current_joint = stack[-1] if stack else None
            i += 1
            continue
        if line.startswith("OFFSET"):
            parts = line.split()
            if current_joint is not None and len(parts) >= 4:
                joints[current_joint].offset = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float32)
            i += 1
            continue
        if line.startswith("CHANNELS"):
            parts = line.split()
            n = int(parts[1])
            channels = parts[2:2 + n]
            if current_joint is not None:
                joints[current_joint].channels = channels
                joints[current_joint].channel_start = channel_cursor
                channel_cursor += len(channels)
            i += 1
            continue
        i += 1

    if motion_start < 0:
        raise RuntimeError(f"Invalid BVH without MOTION section: {path}")

    while motion_start < len(lines):
        line = lines[motion_start].strip()
        if line.startswith("Frames:"):
            frame_count = int(line.split(":", maxsplit=1)[1].strip())
        elif line.startswith("Frame Time:"):
            frame_time = float(line.split(":", maxsplit=1)[1].strip())
            motion_start += 1
            break
        motion_start += 1

    if frame_count <= 0 or frame_time <= 0:
        raise RuntimeError(f"Invalid motion metadata in: {path}")

    values: List[List[float]] = []
    for line in lines[motion_start:]:
        line = line.strip()
        if not line:
            continue
        nums = [float(x) for x in line.split()]
        if nums:
            values.append(nums)
        if len(values) >= frame_count:
            break

    motion = np.asarray(values, dtype=np.float32)
    if motion.shape[0] != frame_count or motion.shape[1] != channel_cursor:
        raise RuntimeError(f"Unexpected motion shape in {path}: {motion.shape}, expected=({frame_count}, {channel_cursor})")
    return joints, motion, 1.0 / frame_time


def rotation_matrix(axis: str, angle_deg: float) -> np.ndarray:
    angle = math.radians(float(angle_deg))
    c = math.cos(angle)
    s = math.sin(angle)
    if axis == "X":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)
    if axis == "Y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    if axis == "Z":
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    raise ValueError(f"Unknown axis: {axis}")


def bvh_to_sequence(joints: Sequence[JointSpec], motion: np.ndarray) -> np.ndarray:
    num_frames = motion.shape[0]
    num_joints = len(joints)
    positions = np.zeros((num_frames, num_joints, 3), dtype=np.float32)
    global_rots = np.zeros((num_frames, num_joints, 3, 3), dtype=np.float32)

    for t in range(num_frames):
        frame = motion[t]
        for j, joint in enumerate(joints):
            local_pos = joint.offset.astype(np.float32).copy()
            local_rot = np.eye(3, dtype=np.float32)
            for idx, channel in enumerate(joint.channels):
                value = frame[joint.channel_start + idx]
                if channel.endswith("position"):
                    axis = channel[0].upper()
                    if axis == "X":
                        local_pos[0] += value
                    elif axis == "Y":
                        local_pos[1] += value
                    elif axis == "Z":
                        local_pos[2] += value
                elif channel.endswith("rotation"):
                    local_rot = local_rot @ rotation_matrix(channel[0].upper(), value)

            if joint.parent is None:
                positions[t, j] = local_pos
                global_rots[t, j] = local_rot
            else:
                parent_rot = global_rots[t, joint.parent]
                parent_pos = positions[t, joint.parent]
                positions[t, j] = parent_pos + parent_rot @ local_pos
                global_rots[t, j] = parent_rot @ local_rot

    visibility = np.ones((num_frames, num_joints, 1), dtype=np.float32)
    return np.concatenate([positions, visibility], axis=2)


def downsample_sequence(seq: np.ndarray, src_fps: float, target_fps: float, max_frames: int) -> np.ndarray:
    if seq.shape[0] == 0:
        return seq
    stride = max(1, int(round(src_fps / max(target_fps, 1e-6))))
    sampled = seq[::stride]
    if max_frames > 0:
        sampled = sampled[:max_frames]
    return sampled.astype(np.float32, copy=False)


def build_manifest(
    raw_dir: Path,
    out_dir: Path,
    mode: str,
    target_fps: float,
    max_frames: int,
    max_samples: int,
    bvh_dir_override: Optional[Path] = None,
    info_csv_override: Optional[Path] = None,
) -> Path:
    bvh_dir = bvh_dir_override if bvh_dir_override is not None else raw_dir / "BVH"
    info_csv = info_csv_override if info_csv_override is not None else raw_dir / "file-info.csv"
    if not bvh_dir.exists():
        raise RuntimeError(f"Missing BVH directory: {bvh_dir}")
    if not info_csv.exists():
        raise RuntimeError(f"Missing metadata csv: {info_csv}")

    out_dir.mkdir(parents=True, exist_ok=True)
    seq_dir = out_dir / "skeleton_npz"
    seq_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "skeleton_manifest.csv"

    rows = list(iter_rows(info_csv))
    if not rows:
        raise RuntimeError(f"No rows found in: {info_csv}")

    fieldnames = list(rows[0].keys())
    filename_col = find_column(fieldnames, FILENAME_COLUMNS)
    label_col = find_column(fieldnames, LABEL_COLUMNS)
    actor_col = find_column(fieldnames, ACTOR_COLUMNS)
    take_col = find_column(fieldnames, TAKE_COLUMNS)
    scene_col = find_column(fieldnames, SCENE_COLUMNS)
    file_index = build_file_index(bvh_dir)

    manifest_rows: List[Dict[str, str]] = []
    kept = 0
    skipped = 0

    for idx, row in enumerate(rows):
        if 0 < max_samples <= idx:
            break

        bvh_path = resolve_bvh_path(row, bvh_dir, file_index, filename_col)
        if bvh_path is None:
            skipped += 1
            continue

        raw_label = row.get(label_col, "") if label_col else ""
        inferred = infer_metadata_from_name(bvh_path)
        if not raw_label:
            raw_label = inferred["label_raw"]
        label = map_label(raw_label, mode=mode)
        if label is None:
            skipped += 1
            continue

        try:
            joints, motion, src_fps = parse_bvh(bvh_path)
            seq = bvh_to_sequence(joints, motion)
            seq = downsample_sequence(seq, src_fps=src_fps, target_fps=target_fps, max_frames=max_frames)
        except Exception as exc:
            print(f"[WARN] failed to parse {bvh_path.name}: {exc}")
            skipped += 1
            continue

        if seq.shape[0] == 0:
            skipped += 1
            continue

        actor = row.get(actor_col, "") if actor_col else inferred["actor"]
        take = row.get(take_col, "") if take_col else inferred["take"]
        scene_id = row.get(scene_col, "") if scene_col else inferred["scene_id"]
        actor = str(actor).strip() or "unknown_actor"
        scene_id = str(scene_id).strip() or "scene0"
        take = str(take).strip() or "take0"

        utt_id = bvh_path.stem
        out_npz = seq_dir / f"{utt_id}.npz"
        np.savez_compressed(out_npz, keypoints=seq)

        manifest_rows.append(
            {
                "utt_id": utt_id,
                "dialog": scene_id,
                "group_id": actor,
                "actor": actor,
                "scene_id": scene_id,
                "take": take,
                "label_raw": raw_label,
                "label": label,
                "num_frames": str(int(seq.shape[0])),
                "num_joints": str(int(seq.shape[1])),
                "src_fps": f"{src_fps:.6f}",
                "seq_path": str(out_npz.resolve()),
                "source_path": str(bvh_path),
            }
        )
        kept += 1
        if kept % 100 == 0:
            print(f"[INFO] kept={kept}, skipped={skipped}")

    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "utt_id",
                "dialog",
                "group_id",
                "actor",
                "scene_id",
                "take",
                "label_raw",
                "label",
                "num_frames",
                "num_joints",
                "src_fps",
                "seq_path",
                "source_path",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"[DONE] kept={kept}, skipped={skipped}, out_csv={out_csv.resolve()}")
    return out_csv


def parse_args():
    parser = argparse.ArgumentParser("Convert PhysioNet kinematic BVH files into skeleton npz manifest")
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="datasets/kinematic_actors_emotions/raw",
        help="Directory containing BVH/ and file-info.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="experiments/pose/data/kinematic_actors_skeleton",
    )
    parser.add_argument("--mode", type=str, default="4class", choices=["4class", "7class"])
    parser.add_argument("--target-fps", type=float, default=15.0)
    parser.add_argument("--max-frames", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--bvh-dir", type=str, default="", help="Override BVH root directory")
    parser.add_argument("--info-csv", type=str, default="", help="Override metadata csv path")
    return parser.parse_args()


def main():
    args = parse_args()
    build_manifest(
        raw_dir=Path(args.raw_dir).expanduser().resolve(),
        out_dir=Path(args.out_dir).expanduser().resolve(),
        mode=args.mode,
        target_fps=args.target_fps,
        max_frames=args.max_frames,
        max_samples=args.max_samples,
        bvh_dir_override=Path(args.bvh_dir).expanduser().resolve() if args.bvh_dir else None,
        info_csv_override=Path(args.info_csv).expanduser().resolve() if args.info_csv else None,
    )


if __name__ == "__main__":
    main()
