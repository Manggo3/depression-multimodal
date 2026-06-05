import argparse
import csv
import shutil
from pathlib import Path
from typing import Dict, List


EMOTION_TO_START_ID: Dict[str, str] = {
    "Neutral": "001",
    "Happy": "065",
    "Angry": "073",
    "Sad": "081",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Build a BEAT-style dry-run source dataset by copying a small 4-class subset from Kinematic Actors Emotions."
    )
    parser.add_argument(
        "--kinematic-root",
        type=str,
        default="datasets/kinematic_actors_emotions/raw",
        help="Kinematic raw root containing file-info.csv and BVH/",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="datasets/beat_dryrun",
        help="Output root for BEAT-style dry-run data.",
    )
    parser.add_argument(
        "--actors",
        nargs="+",
        default=["F01", "F02", "M01", "M02"],
        help="Actors to sample from the Kinematic dataset.",
    )
    return parser.parse_args()


def load_rows(info_csv: Path) -> List[Dict[str, str]]:
    with info_csv.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_rows(rows: List[Dict[str, str]], actors: List[str]) -> List[Dict[str, str]]:
    selected: List[Dict[str, str]] = []
    for actor in actors:
        for emotion in ("Neutral", "Happy", "Angry", "Sad"):
            matched = next(
                (
                    row
                    for row in rows
                    if row.get("actor_ID", "").strip() == actor
                    and row.get("emotion", "").strip() == emotion
                ),
                None,
            )
            if matched is None:
                raise RuntimeError(f"Missing sample for actor={actor}, emotion={emotion}")
            selected.append(matched)
    return selected


def main() -> None:
    args = parse_args()
    kinematic_root = Path(args.kinematic_root).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()
    raw_dir = out_root / "raw"
    meta_dir = out_root / "metadata"
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    info_csv = kinematic_root / "file-info.csv"
    bvh_root = kinematic_root / "BVH"
    rows = load_rows(info_csv)
    selected = build_rows(rows, list(args.actors))

    mapping_rows: List[Dict[str, str]] = []
    for row in selected:
        actor = row["actor_ID"].strip()
        emotion = row["emotion"].strip()
        source_name = row["filename"].strip()
        source_path = bvh_root / actor / f"{source_name}.bvh"
        if not source_path.exists():
            raise FileNotFoundError(f"Missing BVH file: {source_path}")

        start_id = EMOTION_TO_START_ID[emotion]
        out_name = f"{actor}_2_{start_id}_{start_id}.bvh"
        out_path = raw_dir / out_name
        shutil.copy2(source_path, out_path)
        mapping_rows.append(
            {
                "actor": actor,
                "emotion": emotion,
                "label4": {"Neutral": "neu", "Happy": "hap", "Angry": "ang", "Sad": "sad"}[emotion],
                "source_filename": source_name,
                "source_path": str(source_path),
                "beat_filename": out_name,
                "beat_path": str(out_path),
            }
        )

    mapping_csv = meta_dir / "dryrun_mapping.csv"
    with mapping_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "actor",
                "emotion",
                "label4",
                "source_filename",
                "source_path",
                "beat_filename",
                "beat_path",
            ],
        )
        writer.writeheader()
        writer.writerows(mapping_rows)

    print(f"[DONE] copied={len(mapping_rows)} out_root={out_root}")
    print(f"[DONE] mapping_csv={mapping_csv}")


if __name__ == "__main__":
    main()
