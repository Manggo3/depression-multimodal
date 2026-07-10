# -*- coding: utf-8 -*-
"""Train a traditional classifier on handcrafted pose features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_model(model_name: str, seed: int):
    """Build a supported traditional classifier."""
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    if model_name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
    if model_name == "svm_rbf":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        C=2.0,
                        gamma="scale",
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported model_name: {model_name}")


def load_feature_csv(path: Path) -> pd.DataFrame:
    """Load feature csv and validate core columns."""
    df = pd.read_csv(path)
    required = {"sample_id", "label", "split"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def split_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return stable model feature columns."""
    meta_cols = {
        "sample_id",
        "utt_id",
        "dialog",
        "speaker",
        "subject",
        "dataset",
        "split",
        "group",
        "seq_path",
        "label",
        "label_raw",
        "task",
        "num_frames",
        "src_fps",
    }
    return sorted([col for col in df.columns if col not in meta_cols])


def compute_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict[str, float]:
    """Compute core metrics used by the project."""
    labels = sorted(set(y_true) | set(y_pred))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "uar": float(recall_score(y_true, y_pred, average="macro")),
        "labels": labels,
    }


def per_class_recall(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict[str, float]:
    """Compute per-class recall."""
    labels = sorted(set(y_true) | set(y_pred))
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return {label: float(report[label]["recall"]) for label in labels if label in report}


def main():
    parser = argparse.ArgumentParser("Train a traditional pose classifier")
    parser.add_argument("--feature-csv", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--model", type=str, default="random_forest", choices=["random_forest", "extra_trees", "svm_rbf"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-split", type=str, default="val")
    parser.add_argument("--test-split", type=str, default="test")
    parser.add_argument("--train-splits", type=str, default="train")
    args = parser.parse_args()

    feature_csv = Path(args.feature_csv).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_feature_csv(feature_csv)
    feature_names = split_feature_columns(df)
    train_splits = {s.strip() for s in args.train_splits.split(",") if s.strip()}
    val_split = args.val_split.strip()
    test_split = args.test_split.strip()

    train_df = df[df["split"].isin(train_splits)].copy()
    val_df = df[df["split"] == val_split].copy()
    test_df = df[df["split"] == test_split].copy()

    if train_df.empty:
        raise ValueError(f"No training rows found for splits={sorted(train_splits)}")
    if val_df.empty:
        raise ValueError(f"No validation rows found for split={val_split}")
    if test_df.empty:
        raise ValueError(f"No test rows found for split={test_split}")

    x_train = train_df[feature_names].fillna(0.0).values
    y_train = train_df["label"].astype(str).values
    x_val = val_df[feature_names].fillna(0.0).values
    y_val = val_df["label"].astype(str).values
    x_test = test_df[feature_names].fillna(0.0).values
    y_test = test_df["label"].astype(str).values

    model = build_model(args.model, args.seed)
    model.fit(x_train, y_train)

    val_pred = model.predict(x_val)
    test_pred = model.predict(x_test)

    val_metrics = compute_metrics(y_val, val_pred)
    test_metrics = compute_metrics(y_test, test_pred)
    val_recall = per_class_recall(y_val, val_pred)
    test_recall = per_class_recall(y_test, test_pred)

    task_name = str(df["task"].iloc[0]) if "task" in df.columns and not df.empty else "unknown"
    metadata = {
        "model": model,
        "feature_names": feature_names,
        "labels": sorted(df["label"].astype(str).unique().tolist()),
        "task": task_name,
        "feature_csv": str(feature_csv),
        "train_splits": sorted(train_splits),
        "val_split": val_split,
        "test_split": test_split,
        "seed": args.seed,
        "model_name": args.model,
    }

    model_path = out_dir / "model.joblib"
    meta_path = out_dir / "metadata.joblib"
    best_model_path = out_dir / "best_model.joblib"
    best_meta_path = out_dir / "best_model_meta.joblib"
    joblib.dump(model, model_path)
    joblib.dump(metadata, meta_path)
    joblib.dump(model, best_model_path)
    joblib.dump(metadata, best_meta_path)

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        top_features = sorted(
            [{"feature": name, "importance": float(score)} for name, score in zip(feature_names, importances)],
            key=lambda item: item["importance"],
            reverse=True,
        )[:30]
    else:
        top_features = []

    report = {
        "model_name": args.model,
        "feature_csv": str(feature_csv),
        "task": task_name,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "num_features": len(feature_names),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_per_class_recall": val_recall,
        "test_per_class_recall": test_recall,
        "top_features": top_features,
        "test_confusion_matrix": confusion_matrix(y_test, test_pred, labels=metadata["labels"]).tolist(),
        "labels": metadata["labels"],
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    with open(out_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write("Validation\n")
        f.write(classification_report(y_val, val_pred, zero_division=0))
        f.write("\nTest\n")
        f.write(classification_report(y_test, test_pred, zero_division=0))

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
