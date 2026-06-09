"""
阶段 1：从 EmotionTalk mp4 视频中自适应抽帧，生成面部表情帧集和 manifest。

抽帧策略（自适应）：
- 视频时长 < 8s  → 3 帧（20% / 50% / 80%）
- 视频时长 ≥ 8s → 5 帧（10% / 30% / 50% / 70% / 90%）

输出：
- datasets/emotiontalk/extracted_frames/{split}/{utt_id}_frame{N}.jpg
- datasets/emotiontalk/manifests/face_emotiontalk_7class.csv
- datasets/emotiontalk/manifests/face_emotiontalk_7class_{split}.csv
- datasets/emotiontalk/manifests/face_emotiontalk_4class.csv
- datasets/emotiontalk/manifests/face_emotiontalk_4class_{split}.csv
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

MASTER_CSV = PROJECT_ROOT / "datasets" / "emotiontalk" / "manifests" / "emotiontalk_audio_master.csv"
OUT_FRAME_DIR = PROJECT_ROOT / "datasets" / "emotiontalk" / "extracted_frames"
OUT_MANIFEST_DIR = PROJECT_ROOT / "datasets" / "emotiontalk" / "manifests"

# 4 类评估标签
EVAL_LABELS_4 = {"angry", "happy", "neutral", "sad"}

# 自适应抽帧参数
FRAME_CONFIG = {
    (0, 8): {"n_frames": 3, "ratios": [0.2, 0.5, 0.8]},
    (8, float("inf")): {"n_frames": 5, "ratios": [0.1, 0.3, 0.5, 0.7, 0.9]},
}


def parse_args():
    parser = argparse.ArgumentParser("Extract face frames from EmotionTalk mp4 videos.")
    parser.add_argument("--master-csv", type=str, default=str(MASTER_CSV))
    parser.add_argument("--out-frame-dir", type=str, default=str(OUT_FRAME_DIR))
    parser.add_argument("--out-manifest-dir", type=str, default=str(OUT_MANIFEST_DIR))
    parser.add_argument("--max-utt", type=int, default=0, help="Max utterances to process. 0 = all.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="Only count, don't extract.")
    return parser.parse_args()


def get_duration_from_json(json_path: str) -> Optional[float]:
    """从音频 JSON 元数据获取视频时长。"""
    try:
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        dur = data.get("paragraphs", {}).get("duration", 0)
        if dur and dur > 0:
            return float(dur)
    except Exception:
        pass
    return None


def get_frame_config(duration: float) -> Tuple[int, List[float]]:
    """根据时长返回 (帧数, [比例列表])。"""
    for (lo, hi), cfg in FRAME_CONFIG.items():
        if lo <= duration < hi:
            return cfg["n_frames"], cfg["ratios"]
    return 3, [0.2, 0.5, 0.8]  # fallback


def extract_one_utterance(row: Dict, out_frame_dir: Path,
                          dry_run: bool = False) -> Optional[Dict]:
    """处理单个 utterance：抽帧并返回 manifest 行列表。"""
    utt_id = row["utt_id"]
    wav_path = row["wav_path"]
    label_raw = row["label_raw"].strip().lower()
    label_eval = row["label_eval"].strip().lower() if row["label_eval"].strip() else ""
    split = row["split"]
    json_path = row.get("json_path", "")

    # 推导 mp4 路径
    mp4_path_str = wav_path.replace("Audio\\wav", "Multimodal\\Multimodal\\mp4")
    mp4_path_str = mp4_path_str.replace(".wav", ".mp4")
    mp4_path = Path(mp4_path_str)
    if not mp4_path.exists():
        return {"status": "skip", "reason": "mp4_not_found", "utt_id": utt_id}

    # 获取时长（优先预计算值，其次 JSON 元数据，最后视频 fallback）
    duration = row.get("_precomputed_duration")  # 预计算注入
    if duration is None and json_path:
        duration = get_duration_from_json(json_path)

    if duration is None:
        # fallback：打开视频获取时长
        cap = cv2.VideoCapture(str(mp4_path))
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if fps > 0:
                duration = frames / fps
            cap.release()

    if duration is None or duration <= 0:
        return {"status": "skip", "reason": "no_duration", "utt_id": utt_id}

    n_frames, ratios = get_frame_config(duration)

    if dry_run:
        return {
            "status": "dry_run",
            "utt_id": utt_id,
            "duration": round(duration, 2),
            "n_frames": n_frames,
            "ratios": ratios,
            "mp4_path": str(mp4_path),
        }

    # 创建输出子目录
    split_dir = out_frame_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)

    # 打开视频
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return {"status": "skip", "reason": "cannot_open_video", "utt_id": utt_id}

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    frame_rows = []
    for i, ratio in enumerate(ratios):
        target_sec = duration * ratio
        target_frame_idx = int(target_sec * fps)
        target_frame_idx = min(target_frame_idx, int(total_frames) - 1)
        target_frame_idx = max(target_frame_idx, 0)

        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
        ret, frame = cap.read()

        if not ret or frame is None:
            # 尝试从前后几帧读取
            for offset in [1, -1, 2, -2]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx + offset)
                ret, frame = cap.read()
                if ret and frame is not None:
                    break

        if not ret or frame is None:
            continue

        # 保存帧（用 imencode 绕过 cv2.imwrite 的中文路径问题）
        frame_filename = f"{utt_id}_frame{i}.jpg"
        frame_path = split_dir / frame_filename
        ret, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ret:
            frame_path.write_bytes(buf.tobytes())

        frame_rows.append({
            "utt_id": utt_id,
            "frame_idx": i,
            "frame_ratio": round(ratio, 2),
            "image_path": str(frame_path.resolve()),
            "mp4_path": str(mp4_path.resolve()),
            "split": split,
            "label_raw7": label_raw,
            "label_eval4": label_eval,
            "dataset_name": "emotiontalk",
            "duration_sec": round(duration, 2),
            "n_total_frames": n_frames,
        })

    cap.release()
    return {
        "status": "ok",
        "utt_id": utt_id,
        "duration": round(duration, 2),
        "n_frames": n_frames,
        "extracted": len(frame_rows),
        "frame_rows": frame_rows,
    }


def map_7to4(label_raw7: str) -> str:
    """将 7 类原始标签映射到 4 类评估标签。"""
    s = label_raw7.strip().lower()
    if s in EVAL_LABELS_4:
        return s
    return ""


def write_csv(path: Path, rows: List[Dict], fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def precompute_durations(all_rows: List[Dict], workers: int = 4) -> Dict[str, float]:
    """批量预计算所有 utterance 的视频时长（从音频 JSON 元数据）。"""
    print(f"[1/2] Pre-computing durations from audio JSON metadata...")
    durations = {}

    def _get_dur(row):
        json_path = row.get("json_path", "")
        dur = get_duration_from_json(json_path) if json_path else None
        return row["utt_id"], dur

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_get_dur, row) for row in all_rows]
        for i, future in enumerate(as_completed(futures)):
            if i % 2000 == 0:
                print(f"  Duration lookup: {i}/{len(all_rows)}")
            utt_id, dur = future.result()
            durations[utt_id] = dur

    found = sum(1 for v in durations.values() if v is not None)
    print(f"  Duration found for {found}/{len(all_rows)} utterances")
    return durations


def main():
    args = parse_args()

    # 加载主 manifest
    master_csv = Path(args.master_csv)
    with master_csv.open("r", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))

    if args.max_utt > 0:
        all_rows = all_rows[:args.max_utt]

    print(f"Loaded {len(all_rows)} utterances from {master_csv}")

    out_frame_dir = Path(args.out_frame_dir)
    out_manifest_dir = Path(args.out_manifest_dir)

    # 预计算时长
    if not args.dry_run:
        durations_map = precompute_durations(all_rows, workers=args.workers)
    else:
        durations_map = {}

    # 并行抽帧
    t0 = time.perf_counter()
    all_frame_rows = []
    dry_run_rows = []
    stats = Counter()
    processed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for row in all_rows:
            # 注入预计算的时长
            if not args.dry_run:
                dur = durations_map.get(row["utt_id"])
                if dur:
                    row["_precomputed_duration"] = dur
            futures[executor.submit(extract_one_utterance, row, out_frame_dir, args.dry_run)] = row

        for future in as_completed(futures):
            processed += 1
            if processed % 200 == 0:
                elapsed = time.perf_counter() - t0
                rate = processed / max(elapsed, 1)
                eta = (len(all_rows) - processed) / max(rate, 0.01)
                print(f"  Progress: {processed}/{len(all_rows)} ({elapsed:.0f}s, {rate:.1f}/s, ETA {eta:.0f}s)", flush=True)
            result = future.result()
            if result is None:
                stats["error"] += 1
                continue
            stats[result["status"]] += 1
            if result["status"] == "dry_run":
                dry_run_rows.append(result)
            elif result["status"] == "ok":
                all_frame_rows.extend(result.get("frame_rows", []))

    elapsed = time.perf_counter() - t0
    print(f"\n[DONE] Extraction completed in {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"Stats: {dict(stats)}")

    if args.dry_run:
        n_3 = sum(1 for r in dry_run_rows if r.get("n_frames") == 3)
        n_5 = sum(1 for r in dry_run_rows if r.get("n_frames") == 5)
        total_frames = sum(r.get("n_frames", 0) for r in dry_run_rows)
        print(f"\nDry-run report:")
        print(f"  Successful: {len(dry_run_rows)}/{len(all_rows)}")
        print(f"  Skipped: {stats.get('skip', 0)}")
        print(f"  3-frame utt: {n_3} ({100*n_3/max(len(dry_run_rows),1):.0f}%)")
        print(f"  5-frame utt: {n_5} ({100*n_5/max(len(dry_run_rows),1):.0f}%)")
        print(f"  Total frames expected: {total_frames}")
        durations = [r["duration"] for r in dry_run_rows if r.get("duration")]
        if durations:
            import numpy as np
            d = np.array(durations)
            print(f"  Duration: min={d.min():.1f}s, max={d.max():.1f}s, median={np.median(d):.1f}s")
        return

    if not all_frame_rows:
        print("[ERROR] No frames extracted!")
        return

    # ── 生成 manifest ──
    # 为每帧添加 label_eval4（用于 4 类评测）
    for r in all_frame_rows:
        if not r.get("label_eval4"):
            r["label_eval4"] = map_7to4(r.get("label_raw7", ""))

    print(f"\nTotal frame rows: {len(all_frame_rows)}")

    # 统计
    raw7_counts = Counter(r["label_raw7"] for r in all_frame_rows)
    eval4_counts = Counter(r["label_eval4"] for r in all_frame_rows if r["label_eval4"])
    split_counts = Counter(r["split"] for r in all_frame_rows)

    print(f"  7-class distribution: {dict(sorted(raw7_counts.items()))}")
    print(f"  4-class distribution: {dict(sorted(eval4_counts.items()))}")
    print(f"  Split distribution: {dict(sorted(split_counts.items()))}")

    # 7 类 manifest
    fieldnames_7 = ["utt_id", "frame_idx", "frame_ratio", "image_path", "mp4_path",
                    "split", "label_raw7", "label_eval4", "dataset_name",
                    "duration_sec", "n_total_frames"]
    all_7_path = out_manifest_dir / "face_emotiontalk_7class.csv"
    write_csv(all_7_path, all_frame_rows, fieldnames_7)
    print(f"\n[Saved] {all_7_path}")

    # 按 split 分集
    for split in ("train", "val", "test"):
        split_rows = [r for r in all_frame_rows if r["split"] == split]
        split_path = out_manifest_dir / f"face_emotiontalk_7class_{split}.csv"
        write_csv(split_path, split_rows, fieldnames_7)
        print(f"  [Saved] {split}: {len(split_rows)} frames → {split_path}")

    # 4 类 manifest（只保留有 4 类标签的帧）
    eval4_rows = [r for r in all_frame_rows if r["label_eval4"]]
    all_4_path = out_manifest_dir / "face_emotiontalk_4class.csv"
    write_csv(all_4_path, eval4_rows, fieldnames_7)
    print(f"[Saved] {all_4_path}")

    for split in ("train", "val", "test"):
        split_rows = [r for r in eval4_rows if r["split"] == split]
        split_path = out_manifest_dir / f"face_emotiontalk_4class_{split}.csv"
        write_csv(split_path, split_rows, fieldnames_7)
        print(f"  [Saved] {split}: {len(split_rows)} frames → {split_path}")

    # summary
    summary = {
        "num_utterances": len(all_rows),
        "num_utterances_extracted": stats.get("ok", 0),
        "num_utterances_skipped": stats.get("skip", 0),
        "num_frame_rows": len(all_frame_rows),
        "num_4class_frame_rows": len(eval4_rows),
        "raw7_counts": dict(sorted(raw7_counts.items())),
        "eval4_counts": dict(sorted(eval4_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "frame_strategy": {
            "<8s": "3 frames (20%/50%/80%)",
            ">=8s": "5 frames (10%/30%/50%/70%/90%)",
        },
        "elapsed_seconds": round(elapsed, 1),
    }
    summary_path = out_manifest_dir / "face_emotiontalk_7class_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved] {summary_path}")

    print("\n[DONE] Phase 1 - EmotionTalk frame extraction complete!")


if __name__ == "__main__":
    main()
