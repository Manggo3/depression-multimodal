import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional


VAL_GROUPS = {"G00001", "G00012"}
TEST_GROUPS = {"G00003", "G00015"}

TEXT_ROOT_DEFAULT = Path("datasets/emotiontalk/raw/EmotionTalk_HF/Text/Text/json")
OUT_DIR_DEFAULT = Path("datasets/emotiontalk/manifests")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build EmotionTalk text manifests for 3-class sentiment benchmark.")
    parser.add_argument("--text-root", type=str, default=str(TEXT_ROOT_DEFAULT))
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR_DEFAULT))
    return parser.parse_args()


def split_of(group_id: str) -> str:
    if group_id in VAL_GROUPS:
        return "val"
    if group_id in TEST_GROUPS:
        return "test"
    return "train"


def map_text_sentiment(raw7: str) -> Optional[str]:
    s = str(raw7).strip().lower()
    if s == "happy":
        return "positive"
    if s == "neutral":
        return "neutral"
    if s in {"sad", "angry", "disgust", "fear"}:
        return "negative"
    if s == "surprised":
        return None
    return None


def load_text_row(json_path: Path) -> Dict[str, str]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    file_name = str(payload.get("file_name", "")).replace("\\", "/")
    utt_id = Path(file_name).stem if file_name else json_path.stem
    group_id = utt_id.split("_")[0] if "_" in utt_id else json_path.parts[-4]
    raw7 = str(payload.get("emotion_result", "")).strip().lower()
    return {
        "utt_id": utt_id,
        "group_id": group_id,
        "speaker_id": str(payload.get("speaker_id", "")).strip(),
        "split": split_of(group_id),
        "text_json_path": str(json_path.resolve()),
        "text_rel_path": file_name,
        "text": str(payload.get("content", "")).strip(),
        "label_raw7": raw7,
        "text_label_eval": map_text_sentiment(raw7) or "",
    }


def write_csv(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    text_root = Path(args.text_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if not text_root.exists():
        raise FileNotFoundError(f"Text root not found: {text_root}")

    json_files = sorted(text_root.rglob("*.json"))
    if not json_files:
        raise RuntimeError(f"No json files found under: {text_root}")

    rows = [load_text_row(p) for p in json_files]
    rows = [r for r in rows if r["text"]]

    fieldnames = [
        "utt_id",
        "group_id",
        "speaker_id",
        "split",
        "text_json_path",
        "text_rel_path",
        "text",
        "label_raw7",
        "text_label_eval",
    ]

    master_path = out_dir / "emotiontalk_text_master.csv"
    write_csv(master_path, rows, fieldnames)

    filtered = [r for r in rows if r["text_label_eval"]]
    bench_rows = [
        {
            "utt_id": r["utt_id"],
            "group_id": r["group_id"],
            "speaker_id": r["speaker_id"],
            "split": r["split"],
            "text": r["text"],
            "label": r["text_label_eval"],
            "label_raw7": r["label_raw7"],
        }
        for r in filtered
    ]
    bench_fields = ["utt_id", "group_id", "speaker_id", "split", "text", "label", "label_raw7"]

    all_path = out_dir / "text_emotiontalk_3class.csv"
    write_csv(all_path, bench_rows, bench_fields)

    for split in ("train", "val", "test"):
        split_rows = [r for r in bench_rows if r["split"] == split]
        write_csv(out_dir / f"text_emotiontalk_3class_{split}.csv", split_rows, bench_fields)

    raw_counts = Counter(r["label_raw7"] for r in rows)
    eval_counts = Counter(r["label"] for r in bench_rows)
    split_counts = Counter(r["split"] for r in bench_rows)
    summary = {
        "num_all_rows": len(rows),
        "num_eval_rows": len(bench_rows),
        "raw7_counts": dict(sorted(raw_counts.items())),
        "eval3_counts": dict(sorted(eval_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "dropped_labels": ["surprised"],
        "mapping": {
            "happy": "positive",
            "neutral": "neutral",
            "sad": "negative",
            "angry": "negative",
            "disgust": "negative",
            "fear": "negative",
            "surprised": None,
        },
    }
    (out_dir / "text_emotiontalk_3class_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[DONE] master: {master_path}")
    print(f"[DONE] all: {all_path}")
    print(f"[DONE] eval rows: {len(bench_rows)}")
    print(f"[DONE] split counts: {dict(sorted(split_counts.items()))}")
    print(f"[DONE] eval label counts: {dict(sorted(eval_counts.items()))}")


if __name__ == "__main__":
    main()
