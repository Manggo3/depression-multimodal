import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    get_linear_schedule_with_warmup,
)

from face_finetune_utils import (
    build_label_vocab,
    encode_rows,
    load_face_detector,
    load_image_rgb,
    read_face_rows,
    resolve_hf_snapshot_dir,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def class_weight_vector(rows: List[Dict[str, object]], num_labels: int) -> List[float]:
    counts = np.zeros(num_labels, dtype=np.float64)
    for row in rows:
        counts[int(row["label_id"])] += 1.0
    counts[counts == 0] = 1.0
    total = float(counts.sum())
    return (total / (num_labels * counts)).astype(np.float32).tolist()


class FaceDataset(Dataset):
    def __init__(self, rows: List[Dict[str, object]], detector=None):
        self.rows = rows
        self.detector = detector

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.rows[idx]
        rgb = load_image_rgb(str(row["image_path"]), detector=self.detector)
        return {
            "image": Image.fromarray(rgb),
            "labels": int(row["label_id"]),
            "utt_id": str(row["utt_id"]),
            "label_name": str(row["label"]),
        }


def collate_batch(rows: List[Dict[str, object]], image_processor):
    encoded = image_processor(images=[row["image"] for row in rows], return_tensors="pt")
    encoded["labels"] = torch.tensor([int(row["labels"]) for row in rows], dtype=torch.long)
    return encoded


def evaluate(model, loader, device: str, num_labels: int, class_weights: Optional[torch.Tensor]) -> Dict[str, float]:
    model.eval()
    losses: List[float] = []
    y_true: List[int] = []
    y_pred: List[int] = []

    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            logits = model(pixel_values=pixel_values).logits
            loss = F.cross_entropy(logits, labels, weight=class_weights)
            losses.append(float(loss.item()))
            preds = torch.argmax(logits, dim=-1)
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(preds.detach().cpu().tolist())

    metrics = calc_metrics(y_true, y_pred, num_labels)
    metrics["loss"] = float(np.mean(losses)) if losses else math.nan
    return metrics


def parse_args():
    parser = argparse.ArgumentParser("Fine-tune face emotion classifier")
    parser.add_argument("--train-path", type=str, required=True)
    parser.add_argument("--val-path", type=str, required=True)
    parser.add_argument("--model-id", type=str, default="mo-thecreator/vit-Facial-Expression-Recognition")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = read_face_rows(Path(args.train_path).expanduser().resolve())
    val_rows = read_face_rows(Path(args.val_path).expanduser().resolve())
    if args.max_train_samples > 0:
        train_rows = train_rows[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_rows = val_rows[: args.max_val_samples]
    if not train_rows or not val_rows:
        raise RuntimeError("Need non-empty train and val rows.")

    label2id = build_label_vocab(train_rows + val_rows)
    id2label = {idx: label for label, idx in label2id.items()}
    train_rows = encode_rows(train_rows, label2id)
    val_rows = encode_rows(val_rows, label2id)

    (out_dir / "label_mapping.json").write_text(
        json.dumps(
            {
                "model_id": args.model_id,
                "label2id": label2id,
                "id2label": {str(k): v for k, v in id2label.items()},
                "train_size": len(train_rows),
                "val_size": len(val_rows),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    model_ref = str(resolve_hf_snapshot_dir(args.model_id) or args.model_id)
    image_processor = AutoImageProcessor.from_pretrained(model_ref)
    model = AutoModelForImageClassification.from_pretrained(
        model_ref,
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
    )
    model.to(args.device)

    detector = load_face_detector()
    train_ds = FaceDataset(train_rows, detector=detector)
    val_ds = FaceDataset(val_rows, detector=detector)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_batch(batch, image_processor),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_batch(batch, image_processor),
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
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    class_weights = None
    if args.use_class_weights:
        class_weights = torch.tensor(class_weight_vector(train_rows, len(label2id)), dtype=torch.float32, device=args.device)

    history: List[Dict[str, float]] = []
    best_metric = -1.0
    best_dir = out_dir / "best_checkpoint"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses: List[float] = []
        train_true: List[int] = []
        train_pred: List[int] = []

        for batch in train_loader:
            pixel_values = batch["pixel_values"].to(args.device)
            labels = batch["labels"].to(args.device)
            logits = model(pixel_values=pixel_values).logits
            loss = F.cross_entropy(logits, labels, weight=class_weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            preds = torch.argmax(logits, dim=-1)
            train_losses.append(float(loss.item()))
            train_true.extend(labels.detach().cpu().tolist())
            train_pred.extend(preds.detach().cpu().tolist())

        train_metrics = calc_metrics(train_true, train_pred, len(label2id))
        train_metrics["loss"] = float(np.mean(train_losses)) if train_losses else math.nan
        val_metrics = evaluate(model, val_loader, args.device, len(label2id), class_weights)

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
            f"[E{epoch:03d}] train_acc={row['train_acc']:.4f} train_f1={row['train_macro_f1']:.4f} "
            f"val_acc={row['val_acc']:.4f} val_f1={row['val_macro_f1']:.4f} val_uar={row['val_uar']:.4f}"
        )

        if val_metrics["macro_f1"] > best_metric:
            best_metric = val_metrics["macro_f1"]
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            image_processor.save_pretrained(best_dir)
            (best_dir / "label_mapping.json").write_text(
                (out_dir / "label_mapping.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )

    with (out_dir / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    print(f"Saved training history to: {out_dir / 'history.csv'}")
    print(f"Saved best checkpoint to: {best_dir}")


if __name__ == "__main__":
    main()
