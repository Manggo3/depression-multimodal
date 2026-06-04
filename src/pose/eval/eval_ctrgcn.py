import csv
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pose.models.train_ctrgcn import (
    CTRGCNEmotion,
    SkeletonEmotionDataset,
    build_ctrgcn_adjacency,
    compute_metrics,
    load_manifest,
    seed_everything,
    split_by_group,
)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int) -> np.ndarray:
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def per_class_stats(cm: np.ndarray, id2label: Dict[int, str]) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for c in range(cm.shape[0]):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        support = int(cm[c, :].sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        rows.append({"label": id2label[c], "support": support, "precision": precision, "recall": recall, "f1": f1})
    return rows


def save_confusion_csv(cm: np.ndarray, out_csv: Path, id2label: Dict[int, str]) -> None:
    labels = [id2label[i] for i in range(cm.shape[0])]
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred"] + labels)
        for i, row in enumerate(cm):
            writer.writerow([labels[i]] + row.tolist())


def save_confusion_norm_csv(cm: np.ndarray, out_csv: Path, id2label: Dict[int, str]) -> None:
    labels = [id2label[i] for i in range(cm.shape[0])]
    cmf = cm.astype(np.float64)
    row_sum = cmf.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    norm = cmf / row_sum
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred"] + labels)
        for i, row in enumerate(norm):
            writer.writerow([labels[i]] + [f"{x:.6f}" for x in row.tolist()])


def parse_args():
    import argparse

    parser = argparse.ArgumentParser("Evaluate CTR-GCN model and export confusion matrix")
    parser.add_argument("--manifest-csv", type=str, default="experiments/pose/session5_skeleton_shared21/skeleton_manifest.csv")
    parser.add_argument("--checkpoint", type=str, default="experiments/pose/session5_shared21_ctrgcn/best_model.pt")
    parser.add_argument("--out-dir", type=str, default="experiments/pose/session5_shared21_ctrgcn/eval")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "all"])
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--group-key", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    rows = load_manifest(Path(args.manifest_csv).expanduser().resolve())
    ckpt = torch.load(Path(args.checkpoint).expanduser().resolve(), map_location="cpu")
    label2id = {str(k): int(v) for k, v in ckpt["label2id"].items()}
    id2label = {v: k for k, v in label2id.items()}
    rows = [r for r in rows if r["label"] in label2id]
    group_key = ckpt.get("group_key", args.group_key)
    tr_rows, va_rows = split_by_group(rows, args.val_ratio, args.seed, group_key)
    eval_rows = tr_rows if args.split == "train" else va_rows if args.split == "val" else rows
    if len(eval_rows) == 0:
        raise RuntimeError("Empty evaluation set.")
    seq_len = int(ckpt["seq_len"])
    in_channels = int(ckpt["in_channels"])
    num_joints = int(ckpt["num_joints"])
    adjacency = build_ctrgcn_adjacency(num_joints, [tuple(edge) for edge in ckpt["edges"]])
    model = CTRGCNEmotion(
        in_channels,
        len(label2id),
        num_joints,
        adjacency,
        drop_out=float(ckpt.get("dropout", 0.0)),
    )
    model.load_state_dict(ckpt["model_state"])
    ds = SkeletonEmotionDataset(eval_rows, seq_len, label2id)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    confidence_columns = [f"conf_{id2label[i]}" for i in range(len(label2id))]
    y_true: List[int] = []
    y_pred: List[int] = []
    pred_rows: List[Dict[str, str]] = []
    with torch.no_grad():
        for x, y, utt_ids in dl:
            probs = torch.softmax(model(x.to(device)), dim=1)
            pred = torch.argmax(probs, dim=1).detach().cpu().numpy()
            prob_np = probs.detach().cpu().numpy()
            y_np = y.detach().cpu().numpy()
            for i in range(len(utt_ids)):
                yt = int(y_np[i])
                yp = int(pred[i])
                y_true.append(yt)
                y_pred.append(yp)
                row = {"utt_id": str(utt_ids[i]), "true_label": id2label[yt], "pred_label": id2label[yp]}
                for cls_idx in range(len(label2id)):
                    row[f"conf_{id2label[cls_idx]}"] = f"{prob_np[i, cls_idx]:.6f}"
                pred_rows.append(row)
    y_true_np = np.array(y_true, dtype=np.int64)
    y_pred_np = np.array(y_pred, dtype=np.int64)
    cm = confusion_matrix(y_true_np, y_pred_np, len(label2id))
    metrics = compute_metrics(y_true_np, y_pred_np, len(label2id))
    with open(out_dir / "metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "num_samples", "acc", "macro_f1", "uar"])
        writer.writeheader()
        writer.writerow({"split": args.split, "num_samples": len(y_true), "acc": f"{metrics['acc']:.6f}", "macro_f1": f"{metrics['macro_f1']:.6f}", "uar": f"{metrics['uar']:.6f}"})
    with open(out_dir / "per_class_metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "support", "precision", "recall", "f1"])
        writer.writeheader()
        writer.writerows(per_class_stats(cm, id2label))
    with open(out_dir / "predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["utt_id", "true_label", "pred_label"] + confidence_columns)
        writer.writeheader()
        writer.writerows(pred_rows)
    save_confusion_csv(cm, out_dir / "confusion_matrix.csv", id2label)
    save_confusion_norm_csv(cm, out_dir / "confusion_matrix_norm.csv", id2label)
    print("[DONE] split=%s samples=%d acc=%.4f macro_f1=%.4f uar=%.4f" % (args.split, len(y_true), metrics["acc"], metrics["macro_f1"], metrics["uar"]))
    print(f"[DONE] group_key={group_key}")
    print(f"[DONE] out_dir={out_dir}")


if __name__ == "__main__":
    main()
