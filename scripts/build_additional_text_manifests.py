import json
from collections import Counter
from pathlib import Path

import pandas as pd

try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "datasets" / "text_benchmarks"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def map_johnson_label(label: str) -> str:
    mapping = {
        "平淡語氣": "neutral",
        "開心語調": "positive",
        "悲傷語調": "negative",
        "憤怒語調": "negative",
        "厭惡語調": "negative",
        "關切語調": "drop",
        "疑問語調": "drop",
        "驚奇語調": "drop",
    }
    return mapping.get(str(label).strip(), "drop")


def map_tix_label(label_name: str) -> str:
    mapping = {
        "joy": "positive",
        "love": "positive",
        "sadness": "negative",
        "anger": "negative",
        "fear": "negative",
        "surprise": "drop",
    }
    return mapping.get(str(label_name).strip().lower(), "drop")


def build_johnson() -> None:
    out_dir = OUT_ROOT / "johnson_dialogue"
    ensure_dir(out_dir)
    path = hf_hub_download(
        repo_id="Johnson8187/Chinese_Multi-Emotion_Dialogue_Dataset",
        repo_type="dataset",
        filename="data.csv",
    )
    df = pd.read_csv(path)
    df = df.rename(columns={"text": "text_raw", "emotion": "label_raw"})
    df["label_eval"] = df["label_raw"].map(map_johnson_label)
    df["dataset_name"] = "Chinese_Multi-Emotion_Dialogue_Dataset"
    df["text"] = df["text_raw"].astype(str).str.strip()
    df = df[df["text"] != ""].copy()

    df.to_csv(out_dir / "johnson_dialogue_master.csv", index=False, encoding="utf-8-sig")
    eval_df = df[df["label_eval"] != "drop"][["text", "label_eval", "label_raw", "dataset_name"]].copy()
    eval_df = eval_df.rename(columns={"label_eval": "label"})
    eval_df.to_csv(out_dir / "johnson_dialogue_3class_eval.csv", index=False, encoding="utf-8-sig")

    summary = {
        "dataset": "Chinese_Multi-Emotion_Dialogue_Dataset",
        "source_repo": "https://huggingface.co/datasets/Johnson8187/Chinese_Multi-Emotion_Dialogue_Dataset",
        "num_rows_total": int(len(df)),
        "num_rows_eval": int(len(eval_df)),
        "raw_label_counts": Counter(df["label_raw"]).most_common(),
        "eval_label_counts": Counter(eval_df["label"]).most_common(),
        "drop_count": int((df["label_eval"] == "drop").sum()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def build_tix() -> None:
    out_dir = OUT_ROOT / "tix_chinese_sentiment"
    ensure_dir(out_dir)

    split_frames = []
    split_stats = {}
    for split_name, filename in [("train", "data/train.csv"), ("validation", "data/validation.csv"), ("test", "data/test.csv")]:
        path = hf_hub_download(
            repo_id="TIX007/chinese-sentiment",
            repo_type="dataset",
            filename=filename,
        )
        df = pd.read_csv(path)
        df["split"] = split_name
        df["text"] = df["text"].astype(str).str.strip()
        before = len(df)
        df = df[df["text"] != ""].copy()
        dedup_df = df.drop_duplicates(subset=["text", "label_name"]).copy()
        split_stats[split_name] = {
            "rows_before_dedup": int(before),
            "rows_after_empty_filter": int(len(df)),
            "rows_after_dedup": int(len(dedup_df)),
        }
        split_frames.append(dedup_df)

    all_df = pd.concat(split_frames, ignore_index=True)
    all_df = all_df.rename(columns={"label_name": "label_raw", "label_cn": "label_cn_raw"})
    all_df["label_eval"] = all_df["label_raw"].map(map_tix_label)
    all_df["dataset_name"] = "TIX007/chinese-sentiment"
    all_df.to_csv(out_dir / "tix_chinese_sentiment_master.csv", index=False, encoding="utf-8-sig")

    eval_df = all_df[all_df["label_eval"] != "drop"][["text", "label_eval", "label_raw", "label_cn_raw", "split", "dataset_name"]].copy()
    eval_df = eval_df.rename(columns={"label_eval": "label"})
    eval_df.to_csv(out_dir / "tix_chinese_sentiment_3class_eval.csv", index=False, encoding="utf-8-sig")
    test_eval_df = eval_df[eval_df["split"] == "test"].copy()
    test_eval_df.to_csv(out_dir / "tix_chinese_sentiment_3class_test.csv", index=False, encoding="utf-8-sig")

    summary = {
        "dataset": "TIX007/chinese-sentiment",
        "source_repo": "https://huggingface.co/datasets/TIX007/chinese-sentiment",
        "split_stats": split_stats,
        "num_rows_total": int(len(all_df)),
        "num_rows_eval": int(len(eval_df)),
        "num_rows_eval_test": int(len(test_eval_df)),
        "raw_label_counts": Counter(all_df["label_raw"]).most_common(),
        "eval_label_counts": Counter(eval_df["label"]).most_common(),
        "drop_count": int((all_df["label_eval"] == "drop").sum()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    build_johnson()
    build_tix()
    print("[DONE] built additional text manifests")


if __name__ == "__main__":
    main()
