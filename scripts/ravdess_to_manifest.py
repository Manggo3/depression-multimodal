import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# RAVDESS filename format:
# modality-vocal_channel-emotion-intensity-statement-repetition-actor
# e.g. 02-01-05-01-02-01-12.mp4
NAME_RE = re.compile(
    r"^(?P<modality>\d{2})-(?P<vocal_channel>\d{2})-(?P<emotion>\d{2})-"
    r"(?P<intensity>\d{2})-(?P<statement>\d{2})-(?P<repetition>\d{2})-(?P<actor>\d{2})$"
)


EMO_CODE_8CLASS = {
    "01": "neu",   # neutral
    "02": "calm",
    "03": "hap",
    "04": "sad",
    "05": "ang",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}


def map_label_4class(emo_code: str) -> Optional[str]:
    if emo_code in {"01", "02"}:
        return "neu"
    if emo_code == "03":
        return "hap"
    if emo_code == "04":
        return "sad"
    if emo_code == "05":
        return "ang"
    return None


def list_video_files(root: Path) -> List[Path]:
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    return sorted(files)


def parse_ravdess_name(stem: str) -> Optional[Dict[str, str]]:
    m = NAME_RE.match(stem)
    if not m:
        return None
    return m.groupdict()


def get_video_duration_seconds(video_path: Path) -> Optional[float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if fps is None or fps <= 1e-6 or n is None or n <= 0:
        return None
    return float(n / fps)


def build_utt_id(video_path: Path, root: Path) -> str:
    rel = video_path.relative_to(root)
    parts = list(rel.parts[:-1]) + [video_path.stem]
    clean = "_".join(parts).replace("-", "_").replace(" ", "_")
    return f"ravdess_{clean}"


def main():
    parser = argparse.ArgumentParser("Build RAVDESS video manifest for pose pipeline.")
    parser.add_argument(
        "--ravdess-root",
        type=str,
        default="datasets/ravdess/raw",
        help="Root directory that contains extracted RAVDESS videos.",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="datasets/ravdess/manifests/ravdess_video_manifest.csv",
        help="Output manifest csv path.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="4class",
        choices=["4class", "8class"],
        help="4class keeps ang/sad/neu/hap; 8class keeps all RAVDESS emotions.",
    )
    parser.add_argument(
        "--allow-zero-end-time",
        action="store_true",
        help="If duration cannot be read, use end_time=0 instead of skipping.",
    )
    args = parser.parse_args()

    root = Path(args.ravdess_root).expanduser().resolve()
    out_csv = Path(args.out_csv).expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    files = list_video_files(root)
    if not files:
        raise RuntimeError(f"No video files found under: {root}")

    rows: List[Dict[str, str]] = []
    skipped_name = 0
    skipped_label = 0
    skipped_duration = 0

    for vp in files:
        info = parse_ravdess_name(vp.stem)
        if info is None:
            skipped_name += 1
            continue

        emo_code = info["emotion"]
        if args.mode == "4class":
            label = map_label_4class(emo_code)
            if label is None:
                skipped_label += 1
                continue
        else:
            label = EMO_CODE_8CLASS.get(emo_code)
            if label is None:
                skipped_label += 1
                continue

        dur = get_video_duration_seconds(vp)
        if dur is None:
            if args.allow_zero_end_time:
                dur = 0.0
            else:
                skipped_duration += 1
                continue

        utt_id = build_utt_id(vp, root)
        rows.append(
            {
                "utt_id": utt_id,
                "avi_path": str(vp),
                "start_time": "0.0",
                "end_time": f"{dur:.4f}",
                "label": label,
            }
        )

    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["utt_id", "avi_path", "start_time", "end_time", "label"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"[DONE] out_csv={out_csv}")
    print(
        f"[STATS] total_files={len(files)} kept={len(rows)} "
        f"skipped_name={skipped_name} skipped_label={skipped_label} skipped_duration={skipped_duration}"
    )


if __name__ == "__main__":
    main()
