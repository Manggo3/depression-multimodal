"""检查 abhilash88 模型配置"""
from transformers import pipeline

pipe = pipeline("image-classification", model="abhilash88/face-emotion-detection")

# 查看 id2label
print("id2label:", pipe.model.config.id2label)
print("label2id:", pipe.model.config.label2id)
