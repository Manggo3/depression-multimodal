"""生成所有模态的分类别评测图表"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def plot_per_class_f1(results, title, save_path):
    """绘制分类别 F1 柱状图"""
    models = list(results.keys())
    # 收集所有类别
    all_labels = set()
    for model_results in results.values():
        for item in model_results.get('per_class', []):
            all_labels.add(item['label'])
    labels = sorted(all_labels)

    x = np.arange(len(labels))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, model in enumerate(models):
        model_results = results[model]
        f1_scores = []
        for label in labels:
            found = False
            for item in model_results.get('per_class', []):
                if item['label'] == label:
                    f1_scores.append(item['f1'])
                    found = True
                    break
            if not found:
                f1_scores.append(0)
        ax.bar(x + i * width, f1_scores, width, label=model)

    ax.set_xlabel('类别')
    ax.set_ylabel('F1 Score')
    ax.set_title(title)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

def plot_confusion_matrix(cm, labels, title, save_path):
    """绘制混淆矩阵热力图"""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=labels, yticklabels=labels,
           title=title,
           ylabel='真实标签',
           xlabel='预测标签')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

def main():
    output_dir = Path("experiments/per_class/charts")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Audio 模态 - EmotionTalk
    audio_path = Path("experiments/per_class/audio_v2/audio_per_class_summary_emotiontalk_4class.json")
    if audio_path.exists():
        audio_results = load_json(audio_path)
        plot_per_class_f1(audio_results, "Audio 模态分类别 F1 - EmotionTalk", output_dir / "audio_emotiontalk_f1.png")

    # Audio 模态 - CSEMOTIONS
    audio_csemotions_path = Path("experiments/per_class/audio_csemotions/audio_per_class_summary_csemotions_4class.json")
    if audio_csemotions_path.exists():
        audio_csemotions_results = load_json(audio_csemotions_path)
        plot_per_class_f1(audio_csemotions_results, "Audio 模态分类别 F1 - CSEMOTIONS", output_dir / "audio_csemotions_f1.png")

    # Text 模态
    text_path = Path("experiments/per_class/text_v2/text_per_class_summary_emotiontalk_3class.json")
    if text_path.exists():
        text_results = load_json(text_path)
        plot_per_class_f1(text_results, "Text 模态分类别 F1 - EmotionTalk", output_dir / "text_emotiontalk_f1.png")

    # 跨数据集对比
    if audio_path.exists() and audio_csemotions_path.exists():
        audio_et = load_json(audio_path)
        audio_cs = load_json(audio_csemotions_path)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # EmotionTalk
        models = list(audio_et.keys())
        labels = ['angry', 'happy', 'neutral', 'sad']
        x = np.arange(len(labels))
        width = 0.35

        for i, model in enumerate(models):
            f1_scores = []
            for label in labels:
                for item in audio_et[model].get('per_class', []):
                    if item['label'] == label:
                        f1_scores.append(item['f1'])
                        break
                else:
                    f1_scores.append(0)
            axes[0].bar(x + i * width, f1_scores, width, label=model)
        axes[0].set_title('EmotionTalk')
        axes[0].set_ylabel('F1 Score')
        axes[0].set_xticks(x + width / 2)
        axes[0].set_xticklabels(labels)
        axes[0].legend()
        axes[0].set_ylim(0, 1)

        # CSEMOTIONS
        models = list(audio_cs.keys())
        for i, model in enumerate(models):
            f1_scores = []
            for label in labels:
                for item in audio_cs[model].get('per_class', []):
                    if item['label'] == label:
                        f1_scores.append(item['f1'])
                        break
                else:
                    f1_scores.append(0)
            axes[1].bar(x + i * width, f1_scores, width, label=model)
        axes[1].set_title('CSEMOTIONS')
        axes[1].set_ylabel('F1 Score')
        axes[1].set_xticks(x + width / 2)
        axes[1].set_xticklabels(labels)
        axes[1].legend()
        axes[1].set_ylim(0, 1)

        plt.suptitle('Audio 模态跨数据集类别稳定性对比', fontsize=14)
        plt.tight_layout()
        plt.savefig(output_dir / "audio_cross_dataset_f1.png", dpi=150)
        plt.close()
        print(f"Saved: {output_dir / 'audio_cross_dataset_f1.png'}")

    print("\nAll charts generated!")

if __name__ == "__main__":
    main()
