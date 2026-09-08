"""Recompute FER2013 metrics after normalizing the anger/angry label alias."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Mapping


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = (
    PROJECT_ROOT
    / "experiments"
    / "per_class"
    / "face_fer2013"
    / "mo_thecreator_vit_fer2013_per_class.json"
)
DEFAULT_OLD_SUMMARY = (
    PROJECT_ROOT
    / "experiments"
    / "per_class"
    / "face_fer2013"
    / "face_per_class_summary_fer2013.json"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "experiments"
    / "report_v4"
    / "face_fer2013_label_normalization_audit.json"
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--old-summary", type=Path, default=DEFAULT_OLD_SUMMARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_json(path: Path) -> Mapping[str, object]:
    """Load a JSON object from disk."""
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def safe_divide(numerator: int, denominator: int) -> float:
    """Return a guarded floating-point ratio."""
    return numerator / denominator if denominator else 0.0


def round_metric(value: float) -> float:
    """Round metrics consistently for the audit artifact."""
    return round(value, 6)


def recompute_metrics(raw: Mapping[str, object]) -> Dict[str, object]:
    """Normalize prediction labels and recompute overall/per-class metrics."""
    aliases = {"anger": "angry"}
    labels = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    confusion = raw["confusion_matrix"]
    normalized = {label: {pred: 0 for pred in labels} for label in labels}

    for actual in labels:
        for predicted, count in confusion[actual].items():
            normalized_prediction = aliases.get(predicted, predicted)
            if normalized_prediction in normalized[actual]:
                normalized[actual][normalized_prediction] += int(count)

    per_class: Dict[str, Dict[str, object]] = {}
    precision_values = []
    recall_values = []
    f1_values = []
    for label in labels:
        true_positive = normalized[label][label]
        support = sum(normalized[label].values())
        predicted_total = sum(normalized[actual][label] for actual in labels)
        precision = safe_divide(true_positive, predicted_total)
        recall = safe_divide(true_positive, support)
        f1 = safe_divide(2 * precision * recall, precision + recall)
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
        per_class[label] = {
            "precision": round_metric(precision),
            "recall": round_metric(recall),
            "f1": round_metric(f1),
            "support": support,
        }

    total_samples = sum(int(values["support"]) for values in per_class.values())
    correct_samples = sum(normalized[label][label] for label in labels)
    macro_precision = sum(precision_values) / len(labels)
    macro_recall = sum(recall_values) / len(labels)
    macro_f1 = sum(f1_values) / len(labels)
    return {
        "normalization": {
            "prediction_alias": aliases,
            "ground_truth_labels": labels,
        },
        "overall": {
            "accuracy": round_metric(safe_divide(correct_samples, total_samples)),
            "macro_precision": round_metric(macro_precision),
            "macro_recall": round_metric(macro_recall),
            "macro_f1": round_metric(macro_f1),
            "uar": round_metric(macro_recall),
            "total_samples": total_samples,
            "correct_samples": correct_samples,
        },
        "per_class": per_class,
    }


def main() -> int:
    """Generate the V4 face-label audit artifact."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raw = load_json(args.source)
    old_summary = load_json(args.old_summary)["mo_thecreator_vit"]["overall"]
    recomputed = recompute_metrics(raw)
    output = {
        "audit_version": "v4",
        "source": args.source.relative_to(PROJECT_ROOT).as_posix(),
        "reason": (
            "The raw artifact stores predictions named 'anger' while the ground-truth class is named "
            "'angry'. The previous aggregate treated the alias correction inconsistently."
        ),
        **recomputed,
        "superseded_claim": {
            "accuracy": old_summary["accuracy"],
            "macro_f1": old_summary["macro_f1"],
            "uar": old_summary["uar"],
            "status": "rejected_for_v4",
            "reason": (
                "The old summary reports total_samples=2329 while its per-class supports sum to 3589, "
                "and it assigns the 'anger' prediction column inconsistently."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Saved %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
