import argparse
import csv
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional


RECORD_TYPE_META: Dict[int, Dict[str, str]] = {
    0: {"language": "english", "scenario": "speech"},
    1: {"language": "english", "scenario": "conversation"},
    2: {"language": "chinese", "scenario": "speech"},
    3: {"language": "chinese", "scenario": "conversation"},
    4: {"language": "spanish", "scenario": "speech"},
    5: {"language": "spanish", "scenario": "conversation"},
    6: {"language": "japanese", "scenario": "speech"},
    7: {"language": "japanese", "scenario": "conversation"},
}

EMOTION_BY_SPEECH_RANGE = [
    (1, 64, "neutral"),
    (65, 72, "happiness"),
    (73, 80, "anger"),
    (81, 86, "sadness"),
    (87, 94, "contempt"),
    (95, 102, "surprise"),
    (103, 110, "fear"),
    (111, 118, "disgust"),
]

NAME_RE = re.compile(
    r"^(?P<speaker>.+?)_(?P<record_type>[0-7])_(?P<start>\d+)_(?P<end>\d+)$",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build BEAT file-info.csv for downstream BVH->shared21 conversion.")
    parser.add_argument("--bvh-root", type=str, required=True, help="Root directory containing BEAT .bvh files")
    parser.add_argument("--out-csv", type=str, required=True, help="Output file-info.csv path")
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["chinese"],
        choices=["english", "chinese", "spanish", "japanese"],
        help="Keep only these languages",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["speech", "conversation"],
        choices=["speech", "conversation"],
        help="Keep only these scenarios",
    )
    parser.add_argument(
        "--drop-non4class",
        action="store_true",
        help="Drop sequences whose 4-class mapping is empty (e.g. contempt/surprise/fear/disgust).",
    )
    return parser.parse_args()


def iter_bvh_files(root: Path) -> Iterable[Path]:
    for path in root.rglob("*.bvh"):
        if path.is_file():
            yield path.resolve()


def infer_emotion(record_type: int, start_id: int, end_id: int) -> Optional[str]:
    meta = RECORD_TYPE_META.get(record_type)
    if meta is None:
        return None
    if meta["scenario"] == "conversation":
        return "neutral"
    if start_id != end_id:
        return None
    for lo, hi, label in EMOTION_BY_SPEECH_RANGE:
        if lo <= start_id <= hi:
            return label
    return None


def to_label4(emotion: str) -> str:
    mapping = {
        "neutral": "neu",
        "happiness": "hap",
        "anger": "ang",
        "sadness": "sad",
    }
    return mapping.get(emotion, "")


def build_rows(bvh_root: Path, languages: List[str], scenarios: List[str], drop_non4class: bool) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for path in sorted(iter_bvh_files(bvh_root)):
        m = NAME_RE.match(path.stem)
        if not m:
            continue
        speaker = m.group("speaker")
        record_type = int(m.group("record_type"))
        start_id = int(m.group("start"))
        end_id = int(m.group("end"))
        meta = RECORD_TYPE_META.get(record_type)
        if meta is None:
            continue
        if meta["language"] not in languages or meta["scenario"] not in scenarios:
            continue
        emotion = infer_emotion(record_type, start_id, end_id)
        if emotion is None:
            continue
        label4 = to_label4(emotion)
        if drop_non4class and not label4:
            continue
        rows.append(
            {
                "utt_id": path.stem,
                "file_name": path.name,
                "file_path": str(path),
                "actor": speaker,
                "scenario": meta["scenario"],
                "language": meta["language"],
                "record_type": str(record_type),
                "start_id": str(start_id),
                "end_id": str(end_id),
                "emotion": emotion,
                "label4": label4,
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    bvh_root = Path(args.bvh_root).expanduser().resolve()
    out_csv = Path(args.out_csv).expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = build_rows(
        bvh_root=bvh_root,
        languages=args.languages,
        scenarios=args.scenarios,
        drop_non4class=args.drop_non4class,
    )
    fieldnames = [
        "utt_id",
        "file_name",
        "file_path",
        "actor",
        "scenario",
        "language",
        "record_type",
        "start_id",
        "end_id",
        "emotion",
        "label4",
    ]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[DONE] rows={len(rows)} out_csv={out_csv}")


if __name__ == "__main__":
    main()
