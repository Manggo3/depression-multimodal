import csv
import re
from pathlib import Path

ROOT = Path("datasets/iemocap/raw/Session5")
SCRIPT_DIR = Path(__file__).resolve().parent

EMO_DIR = ROOT / "dialog" / "EmoEvaluation"
TRANS_DIR = ROOT / "dialog" / "transcriptions"
WAV_DIR = ROOT / "sentences" / "wav"
AVI_DIR = ROOT / "dialog" / "avi"

# 杈撳嚭鍥哄畾鍒?data.py 鍚岀骇鐩綍
OUTPUT_DIR = Path("datasets/iemocap/manifests")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 浣犲彲浠ユ寜闇€瑕佹敼
KEEP_LABELS = {"ang", "hap", "exc", "sad", "neu", "fru"}

# 杞啓鏂囦欢鏍煎紡锛?
# Ses05F_impro01_F000 [003.6132-006.1700]: Hi, I need an ID.
TRANS_PATTERN = re.compile(
    r"^(?P<utt_id>\S+)\s+\[(?P<start>\d+\.\d+)-(?P<end>\d+\.\d+)\]:\s*(?P<text>.*)$"
)

# EmoEvaluation 涓昏鏍煎紡锛?
# [3.6132 - 6.1700]	Ses05F_impro01_F000	neu	[4.0000, 2.5000, 3.0000]
EMO_PATTERN = re.compile(
    r"^\[(?P<start>\d+\.\d+)\s*-\s*(?P<end>\d+\.\d+)\]\s+"
    r"(?P<utt_id>\S+)\s+"
    r"(?P<label>\w+)\s+"
    r"\[(?P<vad>[^\]]+)\]"
)


def parse_transcription_file(file_path: Path):
    data = {}
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            m = TRANS_PATTERN.match(line)
            if not m:
                continue

            utt_id = m.group("utt_id")
            data[utt_id] = {
                "utt_id": utt_id,
                "start_time": float(m.group("start")),
                "end_time": float(m.group("end")),
                "text": m.group("text").strip(),
            }
    return data


def parse_emo_file(file_path: Path):
    data = {}
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            m = EMO_PATTERN.match(line)
            if not m:
                continue

            utt_id = m.group("utt_id")
            label = m.group("label")

            # 杩囨护鎺?xxx 绛変笉闇€瑕佺殑鏍囩
            if label not in KEEP_LABELS:
                continue

            data[utt_id] = {
                "utt_id": utt_id,
                "start_time": float(m.group("start")),
                "end_time": float(m.group("end")),
                "label": label,
                "vad": m.group("vad").strip(),
            }
    return data


def find_avi_file(dialog_name: str):
    target = dialog_name + ".avi"
    for p in AVI_DIR.rglob(target):
        return p
    return None


def build_label_index():
    emo_data = {}
    utt_to_dialog = {}

    for emo_file in EMO_DIR.glob("*.txt"):
        dialog_name = emo_file.stem
        one_dialog = parse_emo_file(emo_file)

        for utt_id, info in one_dialog.items():
            emo_data[utt_id] = info
            utt_to_dialog[utt_id] = dialog_name

    return emo_data, utt_to_dialog


def build_text_manifest(emo_data):
    rows = []

    for trans_file in TRANS_DIR.glob("*.txt"):
        trans_data = parse_transcription_file(trans_file)

        for utt_id, trans_info in trans_data.items():
            if utt_id not in emo_data:
                continue

            rows.append({
                "utt_id": utt_id,
                "text": trans_info["text"],
                "label": emo_data[utt_id]["label"],
            })

    out_file = OUTPUT_DIR / "text_session5.csv"
    with open(out_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["utt_id", "text", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] {out_file}")


def build_audio_manifest(emo_data, utt_to_dialog):
    rows = []

    for utt_id, info in emo_data.items():
        dialog_name = utt_to_dialog[utt_id]
        wav_path = WAV_DIR / dialog_name / f"{utt_id}.wav"

        if wav_path.exists():
            rows.append({
                "utt_id": utt_id,
                "wav_path": str(wav_path),
                "label": info["label"],
            })

    out_file = OUTPUT_DIR / "audio_session5.csv"
    with open(out_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["utt_id", "wav_path", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] {out_file}")


def build_video_manifest(emo_data, utt_to_dialog):
    rows = []

    for utt_id, info in emo_data.items():
        dialog_name = utt_to_dialog[utt_id]
        avi_path = find_avi_file(dialog_name)

        if avi_path is None:
            continue

        rows.append({
            "utt_id": utt_id,
            "avi_path": str(avi_path),
            "start_time": info["start_time"],
            "end_time": info["end_time"],
            "label": info["label"],
        })

    out_file = OUTPUT_DIR / "video_session5.csv"
    with open(out_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["utt_id", "avi_path", "start_time", "end_time", "label"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] {out_file}")


def main():
    emo_data, utt_to_dialog = build_label_index()
    print("鏈夋晥鏍囩鏍锋湰鏁?", len(emo_data))

    build_text_manifest(emo_data)
    build_audio_manifest(emo_data, utt_to_dialog)
    build_video_manifest(emo_data, utt_to_dialog)

    print("[DONE] 鍏ㄩ儴娓呭崟鐢熸垚瀹屾垚")


if __name__ == "__main__":
    main()

