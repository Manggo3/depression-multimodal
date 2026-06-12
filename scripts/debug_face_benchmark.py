"""调试 Face 评测"""
import csv
from pathlib import Path

csv_path = Path("datasets/emotiontalk/manifests/face_emotiontalk_4class_test_1f.csv")
rows = []
with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    for i, row in enumerate(reader):
        if i < 3:
            print(f"Row {i}: {dict(row)}")
        rows.append(dict(row))

print(f"\nTotal rows: {len(rows)}")
print(f"Columns: {list(rows[0].keys())}")

# 检查 label_eval4 列
label_counts = {}
for row in rows:
    label = row.get("label_eval4", "")
    label_counts[label] = label_counts.get(label, 0) + 1
print(f"\nLabel distribution: {label_counts}")

# 检查 image_path 列
valid_paths = sum(1 for row in rows if row.get("image_path", ""))
print(f"Valid image paths: {valid_paths}")
