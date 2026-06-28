# -*- coding: utf-8 -*-
"""保守型姿态情绪分类器

设计思路：
- 姿态模态判别力弱，强行做 4 分类容易误报
- 改为保守型策略：只有高置信度时才输出具体情绪，否则输出 neutral
- 姿态定位为"风险触发模态"，而非"细粒度情绪分类模态"

使用方式：
    python conservative_pose_classifier.py --checkpoint <path> --manifest-csv <path>
"""
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class ConservativePoseClassifier:
    """保守型姿态情绪分类器

    三种输出状态：
    - neutral: 中性状态（默认）
    - negative-risk: 存在负面情绪风险
    - uncertain: 不确定，需要其他模态确认
    """

    def __init__(
        self,
        model,
        id2label: Dict[int, str],
        tau: float = 0.6,           # 置信度阈值
        delta: float = 0.15,        # 边界阈值
        negative_labels: List[str] = None,  # 负面情绪标签
    ):
        self.model = model
        self.id2label = id2label
        self.label2id = {v: k for k, v in id2label.items()}
        self.tau = tau
        self.delta = delta
        self.negative_labels = negative_labels or ['angry', 'sad', 'fear', 'disgust']

    def predict(self, logits: np.ndarray) -> Dict[str, object]:
        """预测单个样本

        Args:
            logits: 模型输出的原始 logits (num_classes,)

        Returns:
            {
                'raw_label': 原始4分类结果,
                'raw_conf': 原始置信度,
                'conservative_label': 保守型3状态结果,
                'is_negative_risk': 是否为负面情绪风险,
                'needs_confirmation': 是否需要其他模态确认,
                'probs': 各类别概率,
            }
        """
        # 计算概率
        probs = self._softmax(logits)

        # 原始预测
        raw_idx = int(np.argmax(probs))
        raw_label = self.id2label[raw_idx]
        raw_conf = float(probs[raw_idx])

        # 排序概率
        sorted_probs = np.sort(probs)[::-1]
        top1 = sorted_probs[0]
        top2 = sorted_probs[1] if len(sorted_probs) > 1 else 0.0
        margin = top1 - top2

        # 保守型决策
        conservative_label = 'neutral'
        is_negative_risk = False
        needs_confirmation = False

        # 规则 1: 置信度不足 -> uncertain
        if raw_conf < self.tau:
            conservative_label = 'uncertain'
            needs_confirmation = True
        # 规则 2: 边界太小 -> uncertain
        elif margin < self.delta:
            conservative_label = 'uncertain'
            needs_confirmation = True
        # 规则 3: 高置信度非中性 -> 检查是否为负面情绪
        elif raw_label != 'neutral':
            if raw_label in self.negative_labels:
                conservative_label = 'negative-risk'
                is_negative_risk = True
            else:
                conservative_label = raw_label  # happy 等正面情绪

        return {
            'raw_label': raw_label,
            'raw_conf': round(raw_conf, 4),
            'conservative_label': conservative_label,
            'is_negative_risk': is_negative_risk,
            'needs_confirmation': needs_confirmation,
            'probs': {self.id2label[i]: round(float(p), 4) for i, p in enumerate(probs)},
        }

    def predict_batch(self, logits_batch: np.ndarray) -> List[Dict[str, object]]:
        """批量预测"""
        return [self.predict(logits) for logits in logits_batch]

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()


class TwoStagePoseClassifier:
    """两阶段姿态情绪分类器

    第一阶段：neutral vs non-neutral
    第二阶段：只在 non-neutral 上做细分
    """

    def __init__(
        self,
        model,
        id2label: Dict[int, str],
        neutral_threshold: float = 0.5,
    ):
        self.model = model
        self.id2label = id2label
        self.label2id = {v: k for k, v in id2label.items()}
        self.neutral_id = self.label2id.get('neutral', 2)  # 默认 neutral=2
        self.neutral_threshold = neutral_threshold

    def predict(self, logits: np.ndarray) -> Dict[str, object]:
        """两阶段预测"""
        probs = self._softmax(logits)

        # 第一阶段：neutral 概率
        neutral_prob = float(probs[self.neutral_id])

        # 如果 neutral 概率足够高，直接输出 neutral
        if neutral_prob >= self.neutral_threshold:
            return {
                'stage': 1,
                'label': 'neutral',
                'conf': round(neutral_prob, 4),
                'is_neutral': True,
                'probs': {self.id2label[i]: round(float(p), 4) for i, p in enumerate(probs)},
            }

        # 第二阶段：在非 neutral 类别中找最高
        non_neutral_probs = probs.copy()
        non_neutral_probs[self.neutral_id] = 0
        non_neutral_probs = non_neutral_probs / non_neutral_probs.sum()  # 重新归一化

        pred_idx = int(np.argmax(non_neutral_probs))
        pred_label = self.id2label[pred_idx]
        pred_conf = float(non_neutral_probs[pred_idx])

        return {
            'stage': 2,
            'label': pred_label,
            'conf': round(pred_conf, 4),
            'is_neutral': False,
            'probs': {self.id2label[i]: round(float(p), 4) for i, p in enumerate(probs)},
        }

    def predict_batch(self, logits_batch: np.ndarray) -> List[Dict[str, object]]:
        """批量预测"""
        return [self.predict(logits) for logits in logits_batch]

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()


def evaluate_conservative(
    checkpoint_path: str,
    manifest_csv: str,
    out_dir: str,
    tau: float = 0.6,
    delta: float = 0.15,
    split: str = 'val',
):
    """评测保守型分类器"""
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
    ckpt = torch.load(checkpoint_path, map_location='cpu')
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
    model.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in ckpt['model_state'].items()}, strict=False)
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

    # 评测保守型分类器
    conservative = ConservativePoseClassifier(model, id2label, tau=tau, delta=delta)
    results = conservative.predict_batch(all_logits)

    # 统计保守型结果
    conservative_labels = [r['conservative_label'] for r in results]
    neutral_count = sum(1 for l in conservative_labels if l == 'neutral')
    negative_count = sum(1 for l in conservative_labels if l == 'negative-risk')
    uncertain_count = sum(1 for l in conservative_labels if l == 'uncertain')
    specific_count = sum(1 for l in conservative_labels if l not in ['neutral', 'uncertain', 'negative-risk'])

    # 计算保守型准确率（只看被分类为具体情绪的样本）
    correct_conservative = 0
    total_conservative = 0
    for r, true_label in zip(results, all_labels):
        if r['conservative_label'] not in ['uncertain']:
            total_conservative += 1
            if r['conservative_label'] == 'neutral' and id2label[int(true_label)] == 'neutral':
                correct_conservative += 1
            elif r['conservative_label'] == id2label[int(true_label)]:
                correct_conservative += 1

    conservative_acc = correct_conservative / total_conservative if total_conservative > 0 else 0

    # 保存结果
    summary = {
        'original_4class_acc': round(raw_acc, 4),
        'conservative_acc': round(conservative_acc, 4),
        'tau': tau,
        'delta': delta,
        'distribution': {
            'neutral': neutral_count,
            'negative-risk': negative_count,
            'uncertain': uncertain_count,
            'specific_emotion': specific_count,
        },
        'coverage_rate': round(1 - uncertain_count / len(results), 4),
    }

    with open(out_path / 'conservative_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 保存详细结果
    with open(out_path / 'conservative_predictions.csv', 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['idx', 'true_label', 'raw_label', 'raw_conf', 'conservative_label', 'is_negative_risk', 'needs_confirmation'])
        writer.writeheader()
        for idx, (r, true_label) in enumerate(zip(results, all_labels)):
            writer.writerow({
                'idx': idx,
                'true_label': id2label[int(true_label)],
                'raw_label': r['raw_label'],
                'raw_conf': r['raw_conf'],
                'conservative_label': r['conservative_label'],
                'is_negative_risk': r['is_negative_risk'],
                'needs_confirmation': r['needs_confirmation'],
            })

    print(f'\n=== 保守型姿态分类器评测结果 ===')
    print(f'原始 4 分类准确率: {raw_acc:.4f}')
    print(f'保守型准确率: {conservative_acc:.4f}')
    print(f'覆盖率: {summary["coverage_rate"]:.4f}')
    print(f'\n输出分布:')
    print(f'  neutral: {neutral_count} ({neutral_count/len(results)*100:.1f}%)')
    print(f'  negative-risk: {negative_count} ({negative_count/len(results)*100:.1f}%)')
    print(f'  uncertain: {uncertain_count} ({uncertain_count/len(results)*100:.1f}%)')
    print(f'  specific_emotion: {specific_count} ({specific_count/len(results)*100:.1f}%)')
    print(f'\n结果已保存到: {out_path}')

    return summary


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser('Conservative Pose Classifier Evaluation')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--manifest-csv', type=str, required=True)
    parser.add_argument('--out-dir', type=str, default='experiments/pose/conservative_eval')
    parser.add_argument('--tau', type=float, default=0.6, help='Confidence threshold')
    parser.add_argument('--delta', type=float, default=0.15, help='Margin threshold')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val', 'all'])
    args = parser.parse_args()

    evaluate_conservative(
        checkpoint_path=args.checkpoint,
        manifest_csv=args.manifest_csv,
        out_dir=args.out_dir,
        tau=args.tau,
        delta=args.delta,
        split=args.split,
    )
