# -*- coding: utf-8 -*-
"""搜索最优的保守型姿态分类器阈值"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from pathlib import Path

from src.pose.conservative_pose_classifier import ConservativePoseClassifier
from src.pose.models.train_agcn import (
    AGCNEmotion,
    SkeletonEmotionDataset,
    build_agcn_adjacency,
    load_manifest,
    split_by_group,
)
from torch.utils.data import DataLoader


def main():
    checkpoint_path = "experiments/pose/backbone/session5_shared21_agcn_dialog/best_model.pt"
    manifest_csv = "experiments/pose/data/session5_skeleton_shared21/skeleton_manifest_fixed.csv"

    # Load model
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    label2id = {str(k): int(v) for k, v in ckpt['label2id'].items()}
    id2label = {v: k for k, v in label2id.items()}

    # Load data
    rows = load_manifest(Path(manifest_csv))
    rows = [r for r in rows if r['label'] in label2id]
    group_key = ckpt.get('group_key', 'auto')
    tr_rows, va_rows = split_by_group(rows, 0.2, 42, group_key)

    # Build model
    seq_len = int(ckpt['seq_len'])
    in_channels = int(ckpt['in_channels'])
    num_joints = int(ckpt['num_joints'])
    edges = ckpt.get('edges')
    adj = build_agcn_adjacency(num_joints, edges)

    model = AGCNEmotion(in_channels=in_channels, num_classes=len(label2id), num_joints=num_joints, adjacency=adj)
    model.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in ckpt['model_state'].items()}, strict=False)
    model.eval()

    # Get logits
    dataset = SkeletonEmotionDataset(va_rows, seq_len=seq_len, label2id=label2id)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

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

    # Grid search
    print(f'Validation samples: {len(all_labels)}')
    print(f'Label distribution: {dict(zip(*np.unique(all_labels, return_counts=True)))}')
    print()
    print(f'{"tau":<6} {"delta":<6} {"coverage":<10} {"cons_acc":<10} {"neutral":<8} {"neg_risk":<10} {"uncertain":<10} {"specific":<10}')
    print('-' * 70)

    for tau in [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
        for delta in [0.05, 0.1, 0.15, 0.2]:
            classifier = ConservativePoseClassifier(model, id2label, tau=tau, delta=delta)
            results = classifier.predict_batch(all_logits)

            labels = [r['conservative_label'] for r in results]
            neutral_c = sum(1 for l in labels if l == 'neutral')
            neg_c = sum(1 for l in labels if l == 'negative-risk')
            unc_c = sum(1 for l in labels if l == 'uncertain')
            spec_c = sum(1 for l in labels if l not in ['neutral', 'uncertain', 'negative-risk'])

            coverage = 1 - unc_c / len(labels)

            # Accuracy on non-uncertain
            correct = 0
            total = 0
            for r, true_l in zip(results, all_labels):
                if r['conservative_label'] != 'uncertain':
                    total += 1
                    if r['conservative_label'] == id2label[int(true_l)]:
                        correct += 1
            acc = correct / total if total > 0 else 0

            print(f'{tau:<6.2f} {delta:<6.2f} {coverage:<10.2%} {acc:<10.2%} {neutral_c:<8} {neg_c:<10} {unc_c:<10} {spec_c:<10}')


if __name__ == '__main__':
    main()
