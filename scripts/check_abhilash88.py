"""检查 abhilash88 模型输出"""
import cv2
from PIL import Image
from transformers import pipeline

# 读取测试图片
test_image = "datasets/emotiontalk/extracted_frames/test/G00003_11_02_004_frame1.jpg"
img = cv2.imread(test_image)
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
pil_img = Image.fromarray(rgb)

# 测试 abhilash88
pipe = pipeline("image-classification", model="abhilash88/face-emotion-detection")
result = pipe(pil_img)
print("abhilash88 output:", result)
