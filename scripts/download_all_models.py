"""一键下载所有模型

Usage:
    conda activate lq_fptan
    python scripts/download_all_models.py
"""
import subprocess
import sys


def run(cmd, desc):
    print(f"\n{'='*50}")
    print(f"  {desc}")
    print(f"{'='*50}")
    print(f"  > {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"  [FAILED] Return code: {result.returncode}")
    else:
        print(f"  [OK]")


def main():
    print("=" * 50)
    print("  下载所有模型")
    print("=" * 50)

    # Audio models via funasr (uses ModelScope)
    audio_models = [
        "iic/emotion2vec_plus_base",
        "iic/emotion2vec_plus_large",
        "iic/SenseVoiceSmall",
    ]
    for model in audio_models:
        name = model.split("/")[-1]
        run(
            f'python -c "from funasr import AutoModel; AutoModel(model=\'{model}\', disable_update=True); print(\'Done: {name}\')"',
            f"Audio: {name}",
        )

    # Text models via HuggingFace mirror
    import os
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    os.environ["HF_HUB_OFFLINE"] = "0"

    text_models = [
        "uer/roberta-base-finetuned-cluener2020-chinese",
        "hfl/chinese-macbert-base",
        "bert-base-chinese",
        "hfl/chinese-roberta-wwm-ext",
    ]
    for model in text_models:
        name = model.split("/")[-1]
        run(
            f'python -c "import os; os.environ[\'HF_ENDPOINT\']=\'https://hf-mirror.com\'; from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained(\'{model}\'); AutoModel.from_pretrained(\'{model}\'); print(\'Done: {name}\')"',
            f"Text: {name}",
        )

    print("\n" + "=" * 50)
    print("  全部完成!")
    print("=" * 50)


if __name__ == "__main__":
    main()
