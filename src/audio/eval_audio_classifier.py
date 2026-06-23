import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification


def read_audio_rows(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            wav_path = (row.get("wav_path") or row.get("audio_path") or row.get("path") or "").strip()
            label = (row.get("label_eval") or row.get("label") or "").strip()
            if not wav_path or not label:
                continue
            wav = Path(wav_path)
            if not wav.is_absolute():
                wav = (path.parent / wav).resolve()
            rows.append(
                {
                    "utt_id": (row.get("utt_id") or wav.stem).strip(),
                    "wav_path": str(wav),
                    "label": label,
                }
            )
    return rows


def calc_metrics(y_true: List[int], y_pred: List[int], num_labels: int) -> Dict[str, float]:
    acc = float(np.mean(np.array(y_true) == np.array(y_pred))) if y_true else 0.0
    confusion = np.zeros((num_labels, num_labels), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        confusion[t, p] += 1

    f1s: List[float] = []
    recalls: List[float] = []
    for idx in range(num_labels):
        tp = float(confusion[idx, idx])
        fp = float(confusion[:, idx].sum() - tp)
        fn = float(confusion[idx, :].sum() - tp)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
        f1s.append(f1)
        recalls.append(recall)

    return {
        "acc": acc,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "uar": float(np.mean(recalls)) if recalls else 0.0,
    }


class AudioDataset(Dataset):
    def __init__(self, rows: List[Dict[str, str]], target_sr: int, label2id: Dict[str, int]):
        self.rows = [row for row in rows if row["label"] in label2id]
        self.target_sr = target_sr
        self.label2id = label2id

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.rows[idx]
        waveform, sr = torchaudio.load(str(row["wav_path"]))
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, self.target_sr)
        audio = waveform.squeeze(0).numpy().astype(np.float32, copy=False)
        return {
            "input_values": audio,
            "labels": int(self.label2id[row["label"]]),
            "utt_id": row["utt_id"],
            "label_name": row["label"],
        }


def collate_batch(rows: List[Dict[str, object]], feature_extractor):
    padded = feature_extractor.pad(
        [{"input_values": row["input_values"]} for row in rows],
        padding=True,
        return_tensors="pt",
    )
    labels = torch.tensor([int(row["labels"]) for row in rows], dtype=torch.long)
    return {
        "input_values": padded["input_values"],
        "attention_mask": padded.get("attention_mask"),
        "labels": labels,
        "utt_ids": [str(row["utt_id"]) for row in rows],
        "label_names": [str(row["label_name"]) for row in rows],
    }


def parse_args():
    parser = argparse.ArgumentParser("Evaluate fine-tuned audio classifier")
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    label_info = json.loads((checkpoint / "label_mapping.json").read_text(encoding="utf-8"))
    label2id = {str(k): int(v) for k, v in label_info["label2id"].items()}
    id2label = {int(k): str(v) for k, v in label_info["id2label"].items()}

    rows = read_audio_rows(Path(args.data_path).expanduser().resolve())
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    if not rows:
        raise RuntimeError("No evaluation rows found.")

    feature_extractor = AutoFeatureExtractor.from_pretrained(checkpoint)
    model = AutoModelForAudioClassification.from_pretrained(checkpoint)
    model.to(args.device)
    model.eval()

    dataset = AudioDataset(rows, int(getattr(feature_extractor, "sampling_rate", 16000)), label2id)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_batch(batch, feature_extractor),
    )

    y_true: List[int] = []
    y_pred: List[int] = []
    pred_rows: List[Dict[str, object]] = []
    confusion = np.zeros((len(label2id), len(label2id)), dtype=np.int64)

    with torch.no_grad():
        for batch in loader:
            kwargs = {"input_values": batch["input_values"].to(args.device)}
            if batch["attention_mask"] is not None:
                kwargs["attention_mask"] = batch["attention_mask"].to(args.device)
            probs = torch.softmax(model(**kwargs).logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
            labels = batch["labels"]

            y_true.extend(labels.tolist())
            y_pred.extend(preds.detach().cpu().tolist())

            for utt_id, gt_name, pred_id, prob_vec in zip(
                batch["utt_ids"],
                batch["label_names"],
                preds.detach().cpu().tolist(),
                probs.detach().cpu().numpy(),
            ):
                pred_rows.append(
                    {
                        "utt_id": utt_id,
                        "label": gt_name,
                        "pred_label": id2label[int(pred_id)],
                        "pred_score": round(float(np.max(prob_vec)), 6),
                    }
                )

    for t, p in zip(y_true, y_pred):
        confusion[t, p] += 1

    metrics = calc_metrics(y_true, y_pred, len(label2id))
    with (out_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["acc", "macro_f1", "uar", "num_samples"])
        writer.writeheader()
        writer.writerow(
            {
                "acc": round(metrics["acc"], 6),
                "macro_f1": round(metrics["macro_f1"], 6),
                "uar": round(metrics["uar"], 6),
                "num_samples": len(pred_rows),
            }
        )

    with (out_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["utt_id", "label", "pred_label", "pred_score"])
        writer.writeheader()
        writer.writerows(pred_rows)

    with (out_dir / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        label_order = [id2label[idx] for idx in range(len(id2label))]
        writer.writerow(["label"] + label_order)
        for idx, label_name in enumerate(label_order):
            writer.writerow([label_name] + confusion[idx].tolist())

    print(f"Saved metrics to: {out_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
