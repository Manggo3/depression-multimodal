"""下载缺失的面部模型"""
import os
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

from transformers import AutoModel, AutoTokenizer

models = [
    'trpakov/vit-face-expression',
    'mo-thecreator/vit-Facial-Expression-Recognition',
    'dwest1507/emotion-detection-model'
]

for m in models:
    print(f'Downloading {m}...')
    try:
        AutoTokenizer.from_pretrained(m)
        AutoModel.from_pretrained(m)
        print(f'Done: {m}')
    except Exception as e:
        print(f'Error: {e}')

print('All face models downloaded!')
