"""检查 Face 模型输出标签"""
import cv2
import numpy as np

# 读取测试图片
test_image = "datasets/emotiontalk/raw/frames/frame_001.jpg"

# 检查 trpakov_vit
print("Testing trpakov_vit...")
try:
    from transformers import pipeline
    pipe = pipeline("image-classification", model="trpakov/vit-face-expression")
    img = cv2.imread(test_image)
    if img is not None:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = pipe(rgb)
        print(f"  Output: {result}")
except Exception as e:
    print(f"  Error: {e}")

# 检查 mo_thecreator_vit
print("\nTesting mo_thecreator_vit...")
try:
    from transformers import pipeline
    pipe = pipeline("image-classification", model="mo-thecreator/vit-Facial-Expression-Recognition")
    img = cv2.imread(test_image)
    if img is not None:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = pipe(rgb)
        print(f"  Output: {result}")
except Exception as e:
    print(f"  Error: {e}")
