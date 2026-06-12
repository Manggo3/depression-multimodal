"""检查 Text 数据集标签"""
import csv

with open('datasets/emotiontalk/manifests/text_emotiontalk_3class_test.csv', 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    labels = set()
    for i, row in enumerate(reader):
        if i < 5:
            print(f'Row {i}: {dict(row)}')
        label = row.get('label_eval') or row.get('label') or ''
        labels.add(label)
    print(f'Unique labels: {labels}')
