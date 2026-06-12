"""测试人脸检测"""
import cv2
import numpy as np

# 读取测试图片
test_image = "datasets/emotiontalk/extracted_frames/test/G00003_11_02_004_frame1.jpg"
img = cv2.imread(test_image)
print(f"Image shape: {img.shape}")

# 使用 OpenCV Haar 检测器
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.1, 4)
print(f"Detected faces (Haar): {len(faces)}")

# 使用 DNN 检测器
prototxt = "src/face/deploy.prototxt"
caffemodel = "src/face/res10_300x300_ssd_iter_140000.caffemodel"
net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
net.setInput(blob)
detections = net.forward()
print(f"Detected faces (DNN): {detections.shape[2]}")

# 检查置信度
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]
    if confidence > 0.5:
        print(f"  Face {i}: confidence = {confidence:.3f}")
