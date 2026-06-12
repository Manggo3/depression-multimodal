"""检查模型输出标签"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from transformers import pipeline

# 测试 Chinese-Emotion
print("Testing Chinese-Emotion...")
try:
    clf = pipeline("text-classification", model="Johnson8187/Chinese-Emotion", top_k=None)
    result = clf("今天天气真好")
    print(f"  Output: {result}")
except Exception as e:
    print(f"  Error: {e}")

# 测试 Erlangshen-110M
print("\nTesting Erlangshen-110M...")
try:
    clf = pipeline("text-classification", model="IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment", top_k=None)
    result = clf("今天天气真好")
    print(f"  Output: {result}")
except Exception as e:
    print(f"  Error: {e}")
