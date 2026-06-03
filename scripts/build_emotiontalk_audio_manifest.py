"""
构建 EmotionTalk 音频数据的 manifest。

输出格式：
- utt_id: 唯一标识
- wav_path: 音频文件绝对路径
- label_raw: 原始标签 (happy/neutral/sad/angry/disgusted/fearful/surprised)
- label_eval: 评估用标签 (happy/neutral/sad/angry)
- split: train/val/test
- dataset_name: emotiontalk
- json_path: 对应的元数据 json 文件路径
"""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed


# 与文本模态保持一致的 split 划分
VAL_GROUPS = {"G00001", "G00012"}
TEST_GROUPS = {"G00003", "G00015"}

AUDIO_ROOT = Path("datasets/emotiontalk/raw/EmotionTalk_HF/Audio")
OUT_DIR = Path("datasets/emotiontalk/manifests")

# 4 类主表标签：happy, neutral, sad, angry
EVAL_LABELS = {"happy", "neutral", "sad", "angry"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build EmotionTalk audio manifests for 4-class emotion benchmark.")
    parser.add_argument("--audio-root", type=str, default=str(AUDIO_ROOT))
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    parser.add_argument("--max-files", type=int, default=0, help="Max files per split. 0 = no limit.")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers.")
    return parser.parse_args()


def split_of(group_id: str) -> str:
    """根据 group_id 决定 split。"""
    if group_id in VAL_GROUPS:
        return "val"
    if group_id in TEST_GROUPS:
        return "test"
    return "train"


def normalize_audio_label(raw_label: str) -> Optional[str]:
    """
    将原始标签映射到 4 类评估标签。

    原始标签: happy, neutral, sad, angry, disgusted, fearful, surprised
    评估标签: happy, neutral, sad, angry

    映射规则：
    - happy -> happy
    - neutral -> neutral
    - sad -> sad
    - angry -> angry
    - disgusted/fearful/surprised -> None (不在主表中评估)
    """
    s = str(raw_label).strip().lower()
    if s in EVAL_LABELS:
        return s
    return None


def process_one_json(json_path: Path, audio_root: Path) -> Optional[Dict]:
    """处理单个 json 文件并返回记录。"""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as e:
        return None

    # 获取音频路径
    file_path = data.get("file_path", "")
    if not file_path:
        return None

    # 构建完整音频路径
    wav_path = audio_root / "wav" / file_path
    if not wav_path.exists():
        return None

    # 获取原始标签
    raw_label = data.get("emotion_result", "").strip().lower()
    eval_label = normalize_audio_label(raw_label)

    # 从文件路径解析 group_id
    # file_path: G00001/G00001_02/G00001_02_01/G00001_02_01_002.wav
    parts = Path(file_path).parts
    group_id = parts[0] if parts else ""

    return {
        "utt_id": Path(file_path).stem,
        "wav_path": str(wav_path.resolve()),
        "label_raw": raw_label,
        "label_eval": eval_label or "",
        "split": split_of(group_id),
        "dataset_name": "emotiontalk",
        "json_path": str(json_path.resolve()),
        "speaker_id": data.get("speaker_id", ""),
        "content": data.get("content", ""),
    }


def collect_audio_manifest(audio_root: Path, workers: int = 4) -> List[Dict]:
    """
    遍历 Audio/json 目录，收集所有音频文件的元数据。
    """
    json_dir = audio_root / "json"
    all_json_files = list(json_dir.rglob("*.json"))
    print(f"Found {len(all_json_files)} JSON files")

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_one_json, f, audio_root): f for f in all_json_files}
        for i, future in enumerate(as_completed(futures)):
            if i % 1000 == 0:
                print(f"  Processed {i}/{len(all_json_files)} files...")
            result = future.result()
            if result:
                rows.append(result)

    return rows


def write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    audio_root = Path(args.audio_root)
    out_dir = Path(args.out_dir)

    if not audio_root.exists():
        raise FileNotFoundError(f"Audio root not found: {audio_root}")

    print("[1/5] Collecting audio manifest...")
    all_rows = collect_audio_manifest(audio_root, workers=args.workers)
    print(f"  Total rows: {len(all_rows)}")

    if len(all_rows) == 0:
        print("[ERROR] No rows collected. Check JSON paths.")
        return

    # 统计原始标签分布
    raw_counts = Counter(r["label_raw"] for r in all_rows)
    print(f"  Raw label distribution: {dict(sorted(raw_counts.items()))}")

    # 主表：只保留 4 类评估标签的样本
    eval_rows = [r for r in all_rows if r["label_eval"]]
    eval_counts = Counter(r["label_eval"] for r in eval_rows)
    print(f"  Eval (4-class) rows: {len(eval_rows)}")
    print(f"  Eval label distribution: {dict(sorted(eval_counts.items()))}")

    # 统计 split 分布
    split_counts = Counter(r["split"] for r in eval_rows)
    print(f"  Split distribution: {dict(sorted(split_counts.items()))}")

    # 写入主 manifest (所有行，包括无法评估的)
    master_fieldnames = ["utt_id", "wav_path", "label_raw", "label_eval", "split", "dataset_name", "json_path", "speaker_id", "content"]
    master_path = out_dir / "emotiontalk_audio_master.csv"
    write_csv(master_path, all_rows, master_fieldnames)
    print(f"[2/5] Saved master manifest: {master_path}")

    # 写入 4 类评估 manifest
    bench_fieldnames = ["utt_id", "wav_path", "label_raw", "label_eval", "split", "dataset_name"]
    bench_path = out_dir / "audio_emotiontalk_4class.csv"
    bench_rows = [{k: r[k] for k in bench_fieldnames} for r in eval_rows]
    write_csv(bench_path, bench_rows, bench_fieldnames)
    print(f"[3/5] Saved 4-class benchmark manifest: {bench_path}")

    # 按 split 写入
    for split in ("train", "val", "test"):
        split_rows = [{k: r[k] for k in bench_fieldnames} for r in eval_rows if r["split"] == split]
        if args.max_files > 0:
            split_rows = split_rows[:args.max_files]
        split_path = out_dir / f"audio_emotiontalk_4class_{split}.csv"
        write_csv(split_path, split_rows, bench_fieldnames)
        print(f"  Saved {split} split: {len(split_rows)} rows -> {split_path}")

    # 写入 summary
    summary = {
        "num_all_rows": len(all_rows),
        "num_eval_rows": len(eval_rows),
        "raw_label_counts": dict(sorted(raw_counts.items())),
        "eval_label_counts": dict(sorted(eval_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "dropped_labels": ["disgusted", "fearful", "surprised"],
        "mapping": {
            "happy": "happy",
            "neutral": "neutral",
            "sad": "sad",
            "angry": "angry",
            "disgusted": None,
            "fearful": None,
            "surprised": None,
        },
    }
    summary_path = out_dir / "audio_emotiontalk_4class_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4/5] Saved summary: {summary_path}")

    print("[5/5] Done!")
    print(f"\nOutput files:")
    print(f"  - {master_path}")
    print(f"  - {bench_path}")
    print(f"  - audio_emotiontalk_4class_train.csv")
    print(f"  - audio_emotiontalk_4class_val.csv")
    print(f"  - audio_emotiontalk_4class_test.csv")


if __name__ == "__main__":
    main()