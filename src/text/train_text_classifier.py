import argparse
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from text_utils import (
    build_label_vocab,
    class_weight_vector,
    encode_rows,
    read_text_rows,
    remap_rows,
    resolve_label_map,
    save_json,
    split_rows,
    write_rows_csv,
)


DEFAULT_MODEL_ID = "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"


class TextDataset(Dataset):
    def __init__(self, rows: List[Dict[str, object]], tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.rows[idx]
        encoded = self.tokenizer(
            str(row["text"]),
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoded.items()}
        item["labels"] = torch.tensor(int(row["label_id"]), dtype=torch.long)
        item["text"] = str(row["text"])
        item["label"] = str(row["label"])
        return item


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


def collate_batch(rows: List[Dict[str, object]], tokenizer) -> Batch:
    input_ids = [row["input_ids"] for row in rows]
    attention_mask = [row["attention_mask"] for row in rows]
    labels = torch.stack([row["labels"] for row in rows], dim=0)
    padded = tokenizer.pad(
        {"input_ids": input_ids, "attention_mask": attention_mask},
        padding=True,
        return_tensors="pt",
    )
    return Batch(
        input_ids=padded["input_ids"],
        attention_mask=padded["attention_mask"],
        labels=labels,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calc_metrics(y_true: List[int], y_pred: List[int], num_labels: int) -> Dict[str, float]:
    acc = float(np.mean(np.array(y_true) == np.array(y_pred))) if y_true else 0.0

    labels = list(range(num_labels))
    confusion = np.zeros((num_labels, num_labels), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        confusion[t, p] += 1

    per_f1: List[float] = []
    per_recall: List[float] = []
    for idx in labels:
        tp = float(confusion[idx, idx])
        fp = float(confusion[:, idx].sum() - tp)
        fn = float(confusion[idx, :].sum() - tp)
        recall_denom = tp + fn
        precision_denom = tp + fp
        recall = tp / recall_denom if recall_denom > 0 else 0.0
        precision = tp / precision_denom if precision_denom > 0 else 0.0
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2.0 * precision * recall / (precision + recall)
        per_f1.append(f1)
        per_recall.append(recall)

    return {
        "acc": acc,
        "macro_f1": float(np.mean(per_f1)) if per_f1 else 0.0,
        "uar": float(np.mean(per_recall)) if per_recall else 0.0,
    }


def evaluate(model, loader, device: str, num_labels: int) -> Dict[str, float]:
    model.eval()
    losses: List[float] = []
    y_true: List[int] = []
    y_pred: List[int] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch.input_ids.to(device)
            attention_mask = batch.attention_mask.to(device)
            labels = batch.labels.to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = F.cross_entropy(logits, labels)
            losses.append(float(loss.item()))
            preds = torch.argmax(logits, dim=-1)
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(preds.detach().cpu().tolist())

    metrics = calc_metrics(y_true, y_pred, num_labels=num_labels)
    metrics["loss"] = float(np.mean(losses)) if losses else math.nan
    return metrics


def parse_args():
    parser = argparse.ArgumentParser("Fine-tune Chinese emotion text classifier")
    parser.add_argument("--train-path", type=str, default="")
    parser.add_argument("--val-path", type=str, default="")
    parser.add_argument("--data-path", type=str, default="", help="Single csv/jsonl to split automatically")
    parser.add_argument("--text-col", type=str, default="text")
    parser.add_argument("--label-col", type=str, default="label")
    parser.add_argument("--label-scheme", type=str, default="none", choices=["none", "iemocap4"])
    parser.add_argument("--label-map-json", type=str, default="")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-class-weights", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.train_path:
        train_rows = read_text_rows(Path(args.train_path), args.text_col, args.label_col)
        if args.val_path:
            val_rows = read_text_rows(Path(args.val_path), args.text_col, args.label_col)
        else:
            train_rows, val_rows = split_rows(train_rows, val_ratio=args.val_ratio, seed=args.seed)
    elif args.data_path:
        rows = read_text_rows(Path(args.data_path), args.text_col, args.label_col)
        train_rows, val_rows = split_rows(rows, val_ratio=args.val_ratio, seed=args.seed)
    else:
        raise RuntimeError("Please provide either --train-path or --data-path.")

    label_map = resolve_label_map(args.label_map_json, args.label_scheme)
    train_rows = remap_rows(train_rows, label_map)
    val_rows = remap_rows(val_rows, label_map)

    label2id, id2label = build_label_vocab(train_rows + val_rows)
    train_rows = encode_rows(train_rows, label2id)
    val_rows = encode_rows(val_rows, label2id)

    write_rows_csv(train_rows, out_dir / "train_rows.csv")
    write_rows_csv(val_rows, out_dir / "val_rows.csv")
    save_json(
        {
            "model_id": args.model_id,
            "label_scheme": args.label_scheme,
            "label_map": label_map,
            "label2id": label2id,
            "id2label": {str(k): v for k, v in id2label.items()},
        },
        out_dir / "label_mapping.json",
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_id,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )
    model.to(args.device)

    train_dataset = TextDataset(train_rows, tokenizer, args.max_length)
    val_dataset = TextDataset(val_rows, tokenizer, args.max_length)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda rows: collate_batch(rows, tokenizer),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda rows: collate_batch(rows, tokenizer),
    )

    no_decay = {"bias", "LayerNorm.weight"}
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(key in n for key in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(key in n for key in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.lr)
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    class_weights = None
    if args.use_class_weights:
        class_weights = torch.tensor(
            class_weight_vector(train_rows, len(label2id)),
            dtype=torch.float32,
            device=args.device,
        )

    history: List[Dict[str, float]] = []
    best_metric = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses: List[float] = []
        train_true: List[int] = []
        train_pred: List[int] = []

        for batch in train_loader:
            input_ids = batch.input_ids.to(args.device)
            attention_mask = batch.attention_mask.to(args.device)
            labels = batch.labels.to(args.device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = F.cross_entropy(logits, labels, weight=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            train_losses.append(float(loss.item()))
            preds = torch.argmax(logits, dim=-1)
            train_true.extend(labels.detach().cpu().tolist())
            train_pred.extend(preds.detach().cpu().tolist())

        train_metrics = calc_metrics(train_true, train_pred, num_labels=len(label2id))
        train_metrics["loss"] = float(np.mean(train_losses)) if train_losses else math.nan
        val_metrics = evaluate(model, val_loader, args.device, num_labels=len(label2id))

        row = {
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 6),
            "train_acc": round(train_metrics["acc"], 6),
            "train_macro_f1": round(train_metrics["macro_f1"], 6),
            "train_uar": round(train_metrics["uar"], 6),
            "val_loss": round(val_metrics["loss"], 6),
            "val_acc": round(val_metrics["acc"], 6),
            "val_macro_f1": round(val_metrics["macro_f1"], 6),
            "val_uar": round(val_metrics["uar"], 6),
        }
        history.append(row)
        print(
            f"[Epoch {epoch:02d}] "
            f"train_acc={row['train_acc']:.4f} val_acc={row['val_acc']:.4f} "
            f"val_macro_f1={row['val_macro_f1']:.4f} val_uar={row['val_uar']:.4f}"
        )

        score = val_metrics["macro_f1"]
        if score > best_metric:
            best_metric = score
            best_dir = out_dir / "best_model"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            save_json(
                {
                    "epoch": epoch,
                    "val_metrics": row,
                    "device": args.device,
                    "train_size": len(train_rows),
                    "val_size": len(val_rows),
                },
                out_dir / "best_metrics.json",
            )

    history_path = out_dir / "history.csv"
    with history_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    print(f"Saved best model to: {out_dir / 'best_model'}")
    print(f"Saved training history to: {history_path}")


if __name__ == "__main__":
    main()
