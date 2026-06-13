"""调试 Face VIT 模型输出"""
import cv2
import numpy as np
from pathlib import Path

# 读取测试图片
test_image = "datasets/emotiontalk/extracted_frames/test/G00003_11_02_004_frame1.jpg"
img = cv2.imread(test_image)
print(f"Image shape: {img.shape}")

# DNN 检测器
prototxt = "src/face/deploy.prototxt"
caffemodel = "src/face/res10_300x300_ssd_iter_140000.caffemodel"
net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)

h, w = img.shape[:2]
blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
net.setInput(blob)
det = net.forward()

for i in range(det.shape[2]):
    c = det[0, 0, i, 2]
    if c > 0.3:
        box = (det[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
        x1, y1, x2, y2 = box
        x, y, bw, bh = x1, y1, x2 - x1, y2 - y1
        print(f"Face: x={x}, y={y}, w={bw}, h={bh}, conf={c:.3f}")
        roi = img[y:y+bh, x:x+bw]
        print(f"ROI shape: {roi.shape}")

        # 测试 trpakov_vit
        from transformers import pipeline
        from PIL import Image
        pipe = pipeline("image-classification", model="trpakov/vit-face-expression")
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        result = pipe(pil_img)
        print(f"trpakov_vit output: {result}")
        break
