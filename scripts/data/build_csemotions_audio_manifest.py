"""
构建 CSEMOTIONS 音频数据的 manifest。

从 HuggingFace AIDC-AI/CSEMOTIONS 下载数据集，提取音频到本地 WAV 文件，
并生成与 EmotionTalk 格式一致的 manifest CSV。

输出格式：
- utt_id: 唯一标识
- wav_path: 音频文件绝对路径
- label_raw: 原始标签 (happy/neutral/sad/angry/fearful/surprise/playfulness)
- label_eval: 评估用标签 (happy/neutral/sad/angry)
- split: train/val/test
- dataset_name: csemotions
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# 确保 site-packages 在 sys.path 最前面，避免本地 datasets/ 目录干扰
import site as _site
for _sp in _site.getsitepackages():
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

from datasets import load_dataset
import soundfile as sf

# 4 类主表标签：happy, neutral, sad, angry
EVAL_LABELS = {"happy", "neutral", "sad", "angry"}

# CSEMOTIONS 全部 7 类原始标签
CSEMOTIONS_LABELS = {"happy", "neutral", "sad", "angry", "fearful", "surprise", "playfulness"}

# 固定随机种子以保证可复现
RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_AUDIO_DIR = PROJECT_ROOT / "datasets" / "csemotions" / "raw" / "wav"
OUT_DIR = PROJECT_ROOT / "datasets" / "csemotions" / "manifests"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build CSEMOTIONS audio manifests for 4-class emotion benchmark.")
    parser.add_argument("--audio-dir", type=str, default=str(RAW_AUDIO_DIR),
                        help="Directory to save extracted WAV files.")
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR),
                        help="Output directory for manifest files.")
    parser.add_argument("--test-size", type=float, default=0.15,
                        help="Proportion for test split.")
    parser.add_argument("--val-size", type=float, default=0.15,
                        help="Proportion for val split.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED,
                        help="Random seed for split reproducibility.")
    return parser.parse_args()


def normalize_label(raw_label: str) -> Optional[str]:
    """
    将 CSEMOTIONS 原始标签映射到 4 类评估标签。

    原始标签: happy, neutral, sad, angry, fearful, surprise, playfulness
    评估标签: happy, neutral, sad, angry

    映射规则：
    - happy -> happy
    - neutral -> neutral
    - sad -> sad
    - angry -> angry
    - fearful/surprise/playfulness -> None (不在主表中评估)
    """
    s = str(raw_label).strip().lower()
    if s in EVAL_LABELS:
        return s
    return None


def download_and_extract_csemotions(audio_dir: Path) -> List[Dict]:
    """
    从 HuggingFace 下载 CSEMOTIONS 数据集，提取音频到本地 WAV 文件。

    Returns:
        所有样本的元数据列表
    """
    audio_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading CSEMOTIONS from HuggingFace...")
    ds = load_dataset("AIDC-AI/CSEMOTIONS", split="train")
    print(f"  Total samples: {len(ds)}")
    print(f"  Features: {ds.features}")

    rows = []
    print(f"[2/4] Extracting audio to {audio_dir} ...")

    for i, sample in enumerate(ds):
        if i % 500 == 0:
            print(f"  Processing {i}/{len(ds)} samples...")

        audio_data = sample["audio"]
        emotion = sample["emotion"].strip().lower()
        speaker = sample["speaker"].strip()
        text = sample.get("text", "")

        # 构建音频文件名: speaker_emotion_index.wav
        wav_filename = f"{speaker}_{emotion}_{i:04d}.wav"
        wav_path = audio_dir / wav_filename

        # 保存音频到 WAV 文件
        try:
            audio_array = audio_data["array"]
            sampling_rate = audio_data["sampling_rate"]

            # 确保是 numpy 数组
            if not isinstance(audio_array, np.ndarray):
                audio_array = np.array(audio_array)

            sf.write(str(wav_path), audio_array, sampling_rate)
        except Exception as e:
            print(f"  [WARN] Failed to write {wav_path}: {e}")
            continue

        # 构建 utt_id
        utt_id = f"{speaker}_{emotion}_{i:04d}"

        eval_label = normalize_label(emotion)

        rows.append({
            "utt_id": utt_id,
            "wav_path": str(wav_path.resolve()),
            "label_raw": emotion,
            "label_eval": eval_label or "",
            "split": "",  # 稍后分配
            "dataset_name": "csemotions",
            "speaker_id": speaker,
            "content": text,
        })

    print(f"  Extracted {len(rows)} audio files")
    return rows


def assign_splits(rows: List[Dict], test_size: float, val_size: float,
                  seed: int) -> List[Dict]:
    """
    使用分层划分分配 train/val/test 划分。

    分层依据 label_eval（4 类评估标签），确保各类别在各划分中比例一致。
    对于 label_eval 为空的样本，使用 label_raw 作为分层依据。
    """
    from sklearn.model_selection import train_test_split

    # 构建分层标签
    stratify_labels = [r["label_eval"] if r["label_eval"] else f"raw:{r['label_raw']}"
                       for r in rows]

    # 先分出 test
    train_val_indices, test_indices = train_test_split(
        np.arange(len(rows)),
        test_size=test_size,
        random_state=seed,
        stratify=stratify_labels,
    )

    # 构建 train_val 的分层标签
    tv_stratify = [stratify_labels[i] for i in train_val_indices]

    # 从 train_val 中再分出 val
    # val 在原始数据中的占比 = val_size / (1 - test_size)
    val_ratio_of_remaining = val_size / (1.0 - test_size)

    train_indices, val_indices = train_test_split(
        train_val_indices,
        test_size=val_ratio_of_remaining,
        random_state=seed,
        stratify=tv_stratify,
    )

    # 分配 split 标签
    for i in train_indices:
        rows[i]["split"] = "train"
    for i in val_indices:
        rows[i]["split"] = "val"
    for i in test_indices:
        rows[i]["split"] = "test"

    return rows


def write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    audio_dir = Path(args.audio_dir)
    out_dir = Path(args.out_dir)
    np.random.seed(args.seed)

    # Step 1: 下载并提取音频
    all_rows = download_and_extract_csemotions(audio_dir)

    if len(all_rows) == 0:
        print("[ERROR] No audio files extracted. Aborting.")
        return

    # Step 2: 分配 train/val/test 划分
    print("[3/4] Assigning train/val/test splits...")
    all_rows = assign_splits(all_rows, args.test_size, args.val_size, args.seed)

    # 统计
    raw_counts = Counter(r["label_raw"] for r in all_rows)
    eval_rows = [r for r in all_rows if r["label_eval"]]
    eval_counts = Counter(r["label_eval"] for r in eval_rows)
    split_counts = Counter(r["split"] for r in all_rows)
    eval_split_counts = Counter(r["split"] for r in eval_rows)

    print(f"  All rows: {len(all_rows)}")
    print(f"  Raw label distribution: {dict(sorted(raw_counts.items()))}")
    print(f"  Eval (4-class) rows: {len(eval_rows)}")
    print(f"  Eval label distribution: {dict(sorted(eval_counts.items()))}")
    print(f"  Split distribution (all): {dict(sorted(split_counts.items()))}")
    print(f"  Split distribution (eval): {dict(sorted(eval_split_counts.items()))}")

    # Step 3: 写入 manifest 文件
    # 主 manifest (所有行，包括无法评估的)
    master_fieldnames = ["utt_id", "wav_path", "label_raw", "label_eval", "split",
                         "dataset_name", "speaker_id", "content"]
    master_path = out_dir / "csemotions_audio_master.csv"
    write_csv(master_path, all_rows, master_fieldnames)
    print(f"[4/5] Saved master manifest: {master_path}")

    # 4 类评估 manifest
    bench_fieldnames = ["utt_id", "wav_path", "label_raw", "label_eval", "split",
                        "dataset_name"]
    bench_path = out_dir / "audio_csemotions_4class.csv"
    bench_rows = [{k: r[k] for k in bench_fieldnames} for r in eval_rows]
    write_csv(bench_path, bench_rows, bench_fieldnames)
    print(f"[5/5] Saved 4-class benchmark manifest: {bench_path}")

    # 按 split 写入
    for split in ("train", "val", "test"):
        split_rows = [{k: r[k] for k in bench_fieldnames}
                      for r in eval_rows if r["split"] == split]
        split_path = out_dir / f"audio_csemotions_4class_{split}.csv"
        write_csv(split_path, split_rows, bench_fieldnames)
        print(f"  Saved {split} split: {len(split_rows)} rows -> {split_path}")

    # 写入 summary
    # 被丢弃的标签
    dropped = [lbl for lbl in CSEMOTIONS_LABELS if lbl not in EVAL_LABELS]
    summary = {
        "num_all_rows": len(all_rows),
        "num_eval_rows": len(eval_rows),
        "raw_label_counts": dict(sorted(raw_counts.items())),
        "eval_label_counts": dict(sorted(eval_counts.items())),
        "split_counts_all": dict(sorted(split_counts.items())),
        "split_counts_eval": dict(sorted(eval_split_counts.items())),
        "dropped_labels": sorted(dropped),
        "mapping": {
            "happy": "happy",
            "neutral": "neutral",
            "sad": "sad",
            "angry": "angry",
            "fearful": None,
            "surprise": None,
            "playfulness": None,
        },
        "split_params": {
            "test_size": args.test_size,
            "val_size": args.val_size,
            "seed": args.seed,
        },
    }
    summary_path = out_dir / "audio_csemotions_4class_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    print(f"  Saved summary: {summary_path}")

    print("\n[DONE] CSEMOTIONS manifest generation complete!")
    print(f"\nOutput files:")
    print(f"  - {master_path}")
    print(f"  - {bench_path}")
    print(f"  - audio_csemotions_4class_train.csv")
    print(f"  - audio_csemotions_4class_val.csv")
    print(f"  - audio_csemotions_4class_test.csv")
    print(f"  - audio_csemotions_4class_summary.json")


if __name__ == "__main__":
    main()
