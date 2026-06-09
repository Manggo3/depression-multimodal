import argparse
import csv
import random
from pathlib import Path
from typing import Dict, List, Sequence


def load_manifest(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def choose_group_key(rows: Sequence[Dict[str, str]], group_key: str) -> str:
    if group_key != "auto":
        return group_key
    for key in ("group_id", "actor", "dialog", "speaker", "scene_id"):
        if any((r.get(key) or "").strip() for r in rows):
            return key
    return "utt_id"


def write_manifest(path: Path, rows: Sequence[Dict[str, str]], fieldnames: Sequence[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser("Split a manifest into base_train/calib/val by group")
    parser.add_argument("--manifest-csv", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--group-key", type=str, default="auto")
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--calib-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    rows = load_manifest(Path(args.manifest_csv).expanduser().resolve())
    if not rows:
        raise RuntimeError("Empty manifest.")
    fieldnames = list(rows[0].keys())
    group_key = choose_group_key(rows, args.group_key)

    groups = sorted({(r.get(group_key) or "").strip() or r["utt_id"] for r in rows})
    if len(groups) < 3:
        raise RuntimeError(f"Need at least 3 groups for train/calib/val split, got {len(groups)}")

    rng = random.Random(args.seed)
    rng.shuffle(groups)
    n_groups = len(groups)
    n_train = max(1, int(round(n_groups * args.train_ratio)))
    n_calib = max(1, int(round(n_groups * args.calib_ratio)))
    if n_train + n_calib >= n_groups:
        n_calib = max(1, n_groups - n_train - 1)
    if n_calib <= 0:
        n_calib = 1
        n_train = max(1, n_train - 1)
    train_groups = set(groups[:n_train])
    calib_groups = set(groups[n_train:n_train + n_calib])
    val_groups = set(groups[n_train + n_calib:])
    if not val_groups:
        moved = next(iter(calib_groups))
        calib_groups.remove(moved)
        val_groups.add(moved)

    def group_of(row: Dict[str, str]) -> str:
        return (row.get(group_key) or "").strip() or row["utt_id"]

    train_rows = [r for r in rows if group_of(r) in train_groups]
    calib_rows = [r for r in rows if group_of(r) in calib_groups]
    val_rows = [r for r in rows if group_of(r) in val_groups]
    if not train_rows or not calib_rows or not val_rows:
        raise RuntimeError("One of the splits is empty.")

    out_dir = Path(args.out_dir).expanduser().resolve()
    write_manifest(out_dir / "base_train.csv", train_rows, fieldnames)
    write_manifest(out_dir / "calib.csv", calib_rows, fieldnames)
    write_manifest(out_dir / "val.csv", val_rows, fieldnames)

    print(f"[DONE] group_key={group_key}")
    print(f"[DONE] groups train/calib/val={len(train_groups)}/{len(calib_groups)}/{len(val_groups)}")
    print(f"[DONE] rows train/calib/val={len(train_rows)}/{len(calib_rows)}/{len(val_rows)}")
    print(f"[DONE] out_dir={out_dir}")


if __name__ == "__main__":
    main()
