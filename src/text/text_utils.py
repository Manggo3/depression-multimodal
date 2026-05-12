import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


DEFAULT_LABEL_MAPS: Dict[str, Dict[str, Optional[str]]] = {
    "none": {},
    "iemocap4": {
        "ang": "ang",
        "anger": "ang",
        "angry": "ang",
        "hap": "hap",
        "happy": "hap",
        "exc": "hap",
        "excited": "hap",
        "neu": "neu",
        "neutral": "neu",
        "sad": "sad",
        "sadness": "sad",
        "fru": "ang",
        "frustrated": "ang",
        "frustration": "ang",
        "fear": None,
        "fea": None,
        "sur": None,
        "surprise": None,
        "dis": None,
        "disgust": None,
        "oth": None,
        "other": None,
        "xxx": None,
        "unknown": None,
    },
}


def read_text_rows(path: Path, text_col: str = "text", label_col: str = "label") -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    rows: List[Dict[str, str]] = []
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for record in reader:
                text = str(record.get(text_col, "")).strip()
                label = str(record.get(label_col, "")).strip()
                if text:
                    rows.append({"text": text, "label": label})
    elif suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            text = str(record.get(text_col, "")).strip()
            label = str(record.get(label_col, "")).strip()
            if text:
                rows.append({"text": text, "label": label})
    else:
        raise RuntimeError("Only .csv and .jsonl files are supported.")

    if not rows:
        raise RuntimeError(f"No valid text rows found in: {path}")
    return rows


def normalize_label(value: str) -> str:
    return str(value).strip().lower()


def resolve_label_map(label_map_json: str = "", label_scheme: str = "none") -> Dict[str, Optional[str]]:
    merged: Dict[str, Optional[str]] = {}
    if label_scheme in DEFAULT_LABEL_MAPS:
        merged.update(DEFAULT_LABEL_MAPS[label_scheme])
    if label_map_json.strip():
        custom = json.loads(label_map_json)
        merged.update({normalize_label(k): (None if v is None else str(v).strip()) for k, v in custom.items()})
    return merged


def remap_rows(
    rows: Sequence[Dict[str, str]],
    label_map: Dict[str, Optional[str]],
) -> List[Dict[str, str]]:
    mapped: List[Dict[str, str]] = []
    for row in rows:
        raw_label = normalize_label(row["label"])
        new_label = label_map.get(raw_label, row["label"].strip())
        if new_label is None:
            continue
        new_label = str(new_label).strip()
        if not new_label:
            continue
        mapped.append({"text": row["text"], "label": new_label})
    if not mapped:
        raise RuntimeError("No valid rows left after label mapping.")
    return mapped


def split_rows(
    rows: Sequence[Dict[str, str]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1.")

    labels = [str(row["label"]) for row in rows]
    unique_labels = sorted(set(labels))
    rng = random.Random(seed)

    try:
        from sklearn.model_selection import train_test_split

        train_rows, val_rows = train_test_split(
            list(rows),
            test_size=val_ratio,
            random_state=seed,
            shuffle=True,
            stratify=labels if len(unique_labels) > 1 else None,
        )
        return list(train_rows), list(val_rows)
    except Exception:
        pass

    buckets: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        buckets.setdefault(str(row["label"]), []).append(dict(row))
    train_rows: List[Dict[str, str]] = []
    val_rows: List[Dict[str, str]] = []
    for label, bucket in buckets.items():
        rng.shuffle(bucket)
        n_val = max(1, int(round(len(bucket) * val_ratio)))
        if len(bucket) > 1:
            n_val = min(n_val, len(bucket) - 1)
        val_rows.extend(bucket[:n_val])
        train_rows.extend(bucket[n_val:])

    if not train_rows or not val_rows:
        raise RuntimeError("Fallback split failed; please provide explicit train/val files.")

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_rows, val_rows


def build_label_vocab(rows: Sequence[Dict[str, str]]) -> Tuple[Dict[str, int], Dict[int, str]]:
    labels = sorted({str(row["label"]) for row in rows})
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label


def encode_rows(rows: Sequence[Dict[str, str]], label2id: Dict[str, int]) -> List[Dict[str, object]]:
    encoded: List[Dict[str, object]] = []
    for row in rows:
        label = str(row["label"])
        if label not in label2id:
            continue
        encoded.append({"text": row["text"], "label": label, "label_id": label2id[label]})
    if not encoded:
        raise RuntimeError("No rows could be encoded with the current label vocabulary.")
    return encoded


def class_weight_vector(rows: Sequence[Dict[str, object]], num_labels: int) -> List[float]:
    counts = Counter(int(row["label_id"]) for row in rows)
    total = float(sum(counts.values()))
    weights = []
    for idx in range(num_labels):
        count = float(counts.get(idx, 1))
        weights.append(total / max(count * num_labels, 1.0))
    return weights


def write_rows_csv(rows: Sequence[Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"text": row["text"], "label": row["label"]})


def save_json(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
