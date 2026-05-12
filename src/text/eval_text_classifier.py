import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from text_utils import read_text_rows, remap_rows, resolve_label_map


class TextDataset(Dataset):
    def __init__(self, rows: List[Dict[str, str]], tokenizer, label2id: Dict[str, int], max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.rows[idx]
        encoded = self.tokenizer(
            row["text"],
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoded.items()}
        item["text"] = row["text"]
        item["label"] = row["label"]
        item["label_id"] = self.label2id[row["label"]]
        return item


def collate_batch(rows: List[Dict[str, object]], tokenizer):
    padded = tokenizer.pad(
        {
            "input_ids": [row["input_ids"] for row in rows],
            "attention_mask": [row["attention_mask"] for row in rows],
        },
        padding=True,
        return_tensors="pt",
    )
    labels = torch.tensor([int(row["label_id"]) for row in rows], dtype=torch.long)
    return {
        "input_ids": padded["input_ids"],
        "attention_mask": padded["attention_mask"],
        "labels": labels,
        "texts": [str(row["text"]) for row in rows],
        "label_names": [str(row["label"]) for row in rows],
    }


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
        f1 = 0.0 if (precision + recall) == 0 else 2.0 * precision * recall / (precision + recall)
        f1s.append(f1)
        recalls.append(recall)

    return {
        "acc": acc,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "uar": float(np.mean(recalls)) if recalls else 0.0,
    }


def parse_args():
    parser = argparse.ArgumentParser("Evaluate fine-tuned text emotion classifier")
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--text-col", type=str, default="text")
    parser.add_argument("--label-col", type=str, default="label")
    parser.add_argument("--label-scheme", type=str, default="none", choices=["none", "iemocap4"])
    parser.add_argument("--label-map-json", type=str, default="")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    label_info_path = checkpoint.parent / "label_mapping.json"
    if not label_info_path.exists():
        label_info_path = checkpoint / "label_mapping.json"

    if label_info_path.exists():
        label_info = json.loads(label_info_path.read_text(encoding="utf-8"))
        label2id = {str(k): int(v) for k, v in label_info["label2id"].items()}
        id2label = {int(k): str(v) for k, v in label_info["id2label"].items()}
    else:
        config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        label2id = {str(k): int(v) for k, v in config["label2id"].items()}
        id2label = {int(k): str(v) for k, v in config["id2label"].items()}

    rows = read_text_rows(Path(args.data_path), args.text_col, args.label_col)
    rows = remap_rows(rows, resolve_label_map(args.label_map_json, args.label_scheme))
    rows = [row for row in rows if row["label"] in label2id]
    if not rows:
        raise RuntimeError("No rows left for evaluation after label mapping and label filtering.")

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    model.to(args.device)
    model.eval()

    dataset = TextDataset(rows, tokenizer, label2id, args.max_length)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_batch(batch, tokenizer),
    )

    y_true: List[int] = []
    y_pred: List[int] = []
    pred_rows: List[Dict[str, object]] = []
    confusion = np.zeros((len(label2id), len(label2id)), dtype=np.int64)

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(args.device)
            attention_mask = batch["attention_mask"].to(args.device)
            labels = batch["labels"].to(args.device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(preds.detach().cpu().tolist())

            for text, gt_label, pred_id, prob_vec in zip(
                batch["texts"],
                batch["label_names"],
                preds.detach().cpu().tolist(),
                probs.detach().cpu().numpy(),
            ):
                pred_rows.append(
                    {
                        "text": text,
                        "label": gt_label,
                        "pred_label": id2label[int(pred_id)],
                        "pred_score": round(float(np.max(prob_vec)), 6),
                    }
                )

    for t, p in zip(y_true, y_pred):
        confusion[t, p] += 1

    metrics = calc_metrics(y_true, y_pred, len(label2id))
    metrics_path = out_dir / "metrics.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["acc", "macro_f1", "uar", "num_samples"])
        writer.writeheader()
        writer.writerow(
            {
                "acc": round(metrics["acc"], 6),
                "macro_f1": round(metrics["macro_f1"], 6),
                "uar": round(metrics["uar"], 6),
                "num_samples": len(rows),
            }
        )

    pred_path = out_dir / "predictions.csv"
    with pred_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "pred_label", "pred_score"])
        writer.writeheader()
        writer.writerows(pred_rows)

    cm_path = out_dir / "confusion_matrix.csv"
    label_order = [id2label[idx] for idx in range(len(id2label))]
    with cm_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label"] + label_order)
        for idx, label in enumerate(label_order):
            writer.writerow([label] + confusion[idx].tolist())

    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved predictions to: {pred_path}")
    print(f"Saved confusion matrix to: {cm_path}")


if __name__ == "__main__":
    main()
