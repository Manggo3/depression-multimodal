# -*- coding: utf-8 -*-
"""三分类姿态情绪分类器

将原始 4 分类 (angry, happy, neutral, sad) 合并为 3 分类:
- neutral: 中性状态
- negative: 负面情绪 (angry, sad, fear, disgust)
- positive: 正面情绪 (happy)

使用方式:
    python three_class_pose_classifier.py --checkpoint <path> --manifest-csv <path>
"""
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


# 4分类 -> 3分类映射
LABEL_MAPPING_4TO3 = {
    'angry': 'negative',
    'sad': 'negative',
    'fear': 'negative',
    'disgust': 'negative',
    'neutral': 'neutral',
    'happy': 'positive',
}

# 3分类标签
LABEL_3CLASS = ['neutral', 'negative', 'positive']


class ThreeClassPoseClassifier:
    """三分类姿态情绪分类器"""

    def __init__(
        self,
        model,
        id2label: Dict[int, str],
        confidence_threshold: float = 0.0,
    ):
        self.model = model
        self.id2label = id2label
        self.label2id = {v: k for k, v in id2label.items()}
        self.confidence_threshold = confidence_threshold

        # 构建 4->3 映射
        self.map_4to3 = {}
        for label_4, label_3 in LABEL_MAPPING_4TO3.items():
            if label_4 in self.label2id:
                self.map_4to3[self.label2id[label_4]] = label_3

    def predict(self, logits: np.ndarray) -> Dict[str, object]:
        """三分类预测

        将 4 分类 logits 合并为 3 分类概率，然后取最高。
        """
        probs_4 = self._softmax(logits)

        # 合并为 3 分类概率
        probs_3 = {label: 0.0 for label in LABEL_3CLASS}
        for idx_4, prob in enumerate(probs_4):
            label_3 = self.map_4to3.get(idx_4, 'neutral')
            probs_3[label_3] += float(prob)

        # 取最高概率
        pred_label = max(probs_3, key=probs_3.get)
        pred_conf = probs_3[pred_label]

        # 原始 4 分类预测
        raw_idx = int(np.argmax(probs_4))
        raw_label = self.id2label[raw_idx]
        raw_conf = float(probs_4[raw_idx])

        return {
            'raw_label': raw_label,
            'raw_conf': round(raw_conf, 4),
            'label_3class': pred_label,
            'conf_3class': round(pred_conf, 4),
            'probs_3class': {k: round(v, 4) for k, v in probs_3.items()},
            'probs_4class': {self.id2label[i]: round(float(p), 4) for i, p in enumerate(probs_4)},
        }

    def predict_batch(self, logits_batch: np.ndarray) -> List[Dict[str, object]]:
        """批量预测"""
        return [self.predict(logits) for logits in logits_batch]

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()


def evaluate_three_class(
    checkpoint_path: str,
    manifest_csv: str,
    out_dir: str,
    split: str = 'val',
):
    """评测三分类分类器"""
    from src.pose.models.train_agcn import (
        AGCNEmotion,
        SkeletonEmotionDataset,
        build_agcn_adjacency,
        load_manifest,
        seed_everything,
        split_by_group,
    )
    from torch.utils.data import DataLoader

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 加载模型
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    label2id = {str(k): int(v) for k, v in ckpt['label2id'].items()}
    id2label = {v: k for k, v in label2id.items()}

    # 加载数据
    rows = load_manifest(Path(manifest_csv))
    rows = [r for r in rows if r['label'] in label2id]
    group_key = ckpt.get('group_key', 'auto')
    tr_rows, va_rows = split_by_group(rows, 0.2, 42, group_key)
    eval_rows = tr_rows if split == 'train' else va_rows if split == 'val' else rows

    # 构建模型
    seq_len = int(ckpt['seq_len'])
    in_channels = int(ckpt['in_channels'])
    num_joints = int(ckpt['num_joints'])
    edges = ckpt.get('edges')
    adj = build_agcn_adjacency(num_joints, edges)

    model = AGCNEmotion(
        in_channels=in_channels,
        num_classes=len(label2id),
        num_joints=num_joints,
        adjacency=adj,
    )
    model.load_state_dict(
        {k[7:] if k.startswith('module.') else k: v for k, v in ckpt['model_state'].items()},
        strict=False,
    )
    model.eval()

    # 构建数据集
    dataset = SkeletonEmotionDataset(eval_rows, seq_len=seq_len, label2id=label2id)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    # 收集 logits
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            x, y, _ = batch
            logits = model(x)
            all_logits.append(logits.numpy())
            all_labels.append(y.numpy())

    all_logits = np.concatenate(all_logits, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # 评测原始 4 分类
    raw_preds = np.argmax(all_logits, axis=1)
    raw_acc = float(np.mean(raw_preds == all_labels))

    # 评测三分类
    classifier = ThreeClassPoseClassifier(model, id2label)
    results = classifier.predict_batch(all_logits)

    # 转换真实标签为 3 分类
    true_labels_3 = []
    for label in all_labels:
        label_4 = id2label[int(label)]
        label_3 = LABEL_MAPPING_4TO3.get(label_4, 'neutral')
        true_labels_3.append(label_3)

    # 计算三分类指标
    pred_labels_3 = [r['label_3class'] for r in results]
    correct_3 = sum(1 for t, p in zip(true_labels_3, pred_labels_3) if t == p)
    acc_3 = correct_3 / len(true_labels_3)

    # 计算每个类别的指标
    per_class = {}
    for label in LABEL_3CLASS:
        tp = sum(1 for t, p in zip(true_labels_3, pred_labels_3) if t == label and p == label)
        fp = sum(1 for t, p in zip(true_labels_3, pred_labels_3) if t != label and p == label)
        fn = sum(1 for t, p in zip(true_labels_3, pred_labels_3) if t == label and p != label)
        support = sum(1 for t in true_labels_3 if t == label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        per_class[label] = {
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1': round(f1, 4),
            'support': support,
        }

    # 计算 Macro F1 和 UAR
    f1_values = [v['f1'] for v in per_class.values()]
    recall_values = [v['recall'] for v in per_class.values()]
    macro_f1 = sum(f1_values) / len(f1_values)
    uar = sum(recall_values) / len(recall_values)

    # 保存结果
    summary = {
        'original_4class_acc': round(raw_acc, 4),
        'three_class_acc': round(acc_3, 4),
        'three_class_macro_f1': round(macro_f1, 4),
        'three_class_uar': round(uar, 4),
        'per_class': per_class,
        'label_mapping': LABEL_MAPPING_4TO3,
    }

    with open(out_path / 'three_class_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 保存详细结果
    with open(out_path / 'three_class_predictions.csv', 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['idx', 'true_label_4', 'true_label_3', 'pred_label_4', 'pred_conf_4', 'pred_label_3', 'conf_3', 'correct_3'])
        writer.writeheader()
        for idx, (r, true_l, true_l3) in enumerate(zip(results, all_labels, true_labels_3)):
            writer.writerow({
                'idx': idx,
                'true_label_4': id2label[int(true_l)],
                'true_label_3': true_l3,
                'pred_label_4': r['raw_label'],
                'pred_conf_4': r['raw_conf'],
                'pred_label_3': r['label_3class'],
                'conf_3': r['conf_3class'],
                'correct_3': int(r['label_3class'] == true_l3),
            })

    # 打印结果
    print(f'\n=== 三分类评测结果 ===')
    print(f'原始 4 分类准确率: {raw_acc:.4f}')
    print(f'三分类准确率: {acc_3:.4f}')
    print(f'三分类 Macro F1: {macro_f1:.4f}')
    print(f'三分类 UAR: {uar:.4f}')
    print(f'\n各类别指标:')
    for label, metrics in per_class.items():
        print(f'  {label}: P={metrics["precision"]:.4f}, R={metrics["recall"]:.4f}, F1={metrics["f1"]:.4f}, Support={metrics["support"]}')
    print(f'\n结果已保存到: {out_path}')

    return summary


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser('Three-Class Pose Classifier Evaluation')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--manifest-csv', type=str, required=True)
    parser.add_argument('--out-dir', type=str, default='experiments/pose/three_class_eval')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val', 'all'])
    args = parser.parse_args()

    evaluate_three_class(
        checkpoint_path=args.checkpoint,
        manifest_csv=args.manifest_csv,
        out_dir=args.out_dir,
        split=args.split,
    )
