"""下载 Text 模态缺失模型（使用 ModelScope 镜像）"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

from transformers import AutoModel, AutoTokenizer

models = [
    "uer/roberta-base-finetuned-jd-binary-chinese",
    "uer/roberta-base-finetuned-dianping-chinese",
    "uer/roberta-base-finetuned-jd-full-chinese",
    "IDEA-CCNL/Erlangshen-Roberta-330M-Sentiment",
    "WJL110/emotion-classifier",
]

for m in models:
    print(f"Downloading {m}...")
    try:
        AutoTokenizer.from_pretrained(m)
        AutoModel.from_pretrained(m)
        print(f"  Done: {m}")
    except Exception as e:
        print(f"  Error: {e}")

print("\nAll text models downloaded!")
