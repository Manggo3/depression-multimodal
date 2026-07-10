# -*- coding: utf-8 -*-
"""Evaluate a trained traditional pose classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score


def main():
    parser = argparse.ArgumentParser("Evaluate a trained traditional pose classifier")
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--feature-csv", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()

    model_dir = Path(args.model_dir).expanduser().resolve()
    feature_csv = Path(args.feature_csv).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else model_dir / f"eval_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = joblib.load(model_dir / "metadata.joblib")
    model = metadata.get("model")
    if model is None:
        model = joblib.load(model_dir / "model.joblib")
    feature_names = metadata["feature_names"]
    labels = metadata["labels"]

    df = pd.read_csv(feature_csv)
    eval_df = df[df["split"] == args.split].copy()
    if eval_df.empty:
        raise ValueError(f"No rows found for split={args.split}")

    x_eval = eval_df[feature_names].fillna(0.0).values
    y_eval = eval_df["label"].astype(str).values
    pred = model.predict(x_eval)

    report = {
        "split": args.split,
        "rows": int(len(eval_df)),
        "accuracy": float(accuracy_score(y_eval, pred)),
        "macro_f1": float(f1_score(y_eval, pred, average="macro")),
        "uar": float(recall_score(y_eval, pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_eval, pred, labels=labels).tolist(),
        "labels": labels,
        "task": metadata.get("task", "unknown"),
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(out_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(y_eval, pred, zero_division=0))

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
