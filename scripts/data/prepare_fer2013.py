"""将 FER2013 CSV 转换为图片文件并创建 manifest"""
import csv
import os
import numpy as np
from pathlib import Path
from PIL import Image

# FER2013 标签映射
FER2013_LABELS = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral",
}

def prepare_fer2013():
    csv_path = Path("datasets/fer2013/fer2013.csv")
    output_dir = Path("datasets/fer2013/images")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 读取 CSV
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    print(f"Total samples: {len(rows)}")

    # 转换为图片
    manifest_rows = []
    for i, row in enumerate(rows):
        emotion = int(row["emotion"])
        pixels = np.array([int(p) for p in row["pixels"].split()], dtype=np.uint8)
        image = pixels.reshape(48, 48)

        # 保存图片
        label = FER2013_LABELS[emotion]
        img_path = output_dir / f"fer2013_{i:06d}.jpg"
        Image.fromarray(image).save(img_path)

        # 添加到 manifest
        manifest_rows.append({
            "image_path": str(img_path.resolve()),
            "label_eval": label,
            "label_raw": str(emotion),
            "split": row["Usage"].lower(),
            "dataset_name": "fer2013",
        })

        if (i + 1) % 5000 == 0:
            print(f"Processed {i + 1}/{len(rows)}")

    # 保存 manifest
    manifest_dir = Path("datasets/fer2013/manifests")
    manifest_dir.mkdir(parents=True, exist_ok=True)

    # 按 split 分割
    train_rows = [r for r in manifest_rows if r["split"] == "training"]
    test_rows = [r for r in manifest_rows if r["split"] == "publictest"]
    val_rows = [r for r in manifest_rows if r["split"] == "privatetest"]

    for split_name, split_rows in [("train", train_rows), ("test", test_rows), ("val", val_rows)]:
        manifest_path = manifest_dir / f"face_fer2013_{split_name}.csv"
        with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["image_path", "label_eval", "label_raw", "split", "dataset_name"])
            writer.writeheader()
            writer.writerows(split_rows)
        print(f"{split_name}: {len(split_rows)} samples -> {manifest_path}")

    print(f"\nDone! Total images: {len(manifest_rows)}")

if __name__ == "__main__":
    prepare_fer2013()
