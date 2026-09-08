"""Aggregate per-class metrics across the five Session5 pose runs."""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import DefaultDict, Dict, Iterable, List, Mapping


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "report_v4"
    / "pose_repeated_seed_per_class_mean_std.csv"
)


def seed_paths(model: str) -> List[Path]:
    """Return the five per-class metric files for one pose backbone."""
    model_dir = model.lower().replace("-", "")
    seed42 = (
        PROJECT_ROOT
        / "experiments"
        / "pose"
        / "backbone"
        / f"session5_shared21_{model_dir}_dialog_det10"
        / "eval"
        / "per_class_metrics.csv"
    )
    repeated_root = (
        PROJECT_ROOT
        / "experiments"
        / "pose"
        / "ablation"
        / "session5_repeated_seed_pilot"
    )
    return [seed42] + [
        repeated_root / f"{model_dir}_seed{seed}" / "eval" / "per_class_metrics.csv"
        for seed in (52, 62, 72, 82)
    ]


def load_rows(path: Path) -> Iterable[Mapping[str, str]]:
    """Read one per-class CSV file."""
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def aggregate_model(model: str) -> List[Dict[str, object]]:
    """Compute population mean and standard deviation per label."""
    values: DefaultDict[str, DefaultDict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    supports: DefaultDict[str, List[int]] = defaultdict(list)
    paths = seed_paths(model)
    for path in paths:
        for row in load_rows(path):
            label = row["label"]
            supports[label].append(int(row["support"]))
            for metric in ("precision", "recall", "f1"):
                values[label][metric].append(float(row[metric]))

    output: List[Dict[str, object]] = []
    for label in ("ang", "hap", "neu", "sad"):
        if len(supports[label]) != len(paths):
            raise ValueError(f"{model}/{label}: expected {len(paths)} runs")
        if len(set(supports[label])) != 1:
            raise ValueError(f"{model}/{label}: support changed across runs")
        row: Dict[str, object] = {
            "model_name": model,
            "label": label,
            "num_runs": len(paths),
            "support": supports[label][0],
        }
        for metric in ("precision", "recall", "f1"):
            metric_values = values[label][metric]
            row[f"{metric}_mean"] = round(mean(metric_values), 6)
            row[f"{metric}_std"] = round(pstdev(metric_values), 6)
        output.append(row)
    return output


def main() -> int:
    """Write the repeated-seed per-class summary."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    rows = aggregate_model("AGCN") + aggregate_model("CTR-GCN")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    LOGGER.info("Saved %s", OUTPUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
