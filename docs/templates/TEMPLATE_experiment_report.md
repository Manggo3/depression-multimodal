# Experiment Report Template

## Document Info

| Item | Content |
|------|---------|
| **Report ID** | RPT-{MODALITY}-{YYYYMMDD}-{SEQ} |
| **Report Name** | {Experiment Series Name} |
| **Date** | {YYYY-MM-DD} |
| **Author** | {Name} |
| **Reviewer** | {Name} |
| **Version** | v1.0 |

---

## Abstract

{Summarize purpose, methods, results, and conclusions in 200 words}

---

## 1. Overview

### 1.1 Background

{Describe experiment background and motivation}

### 1.2 Objectives

| ID | Objective | Acceptance Criteria | Achieved |
|----|-----------|---------------------|----------|
| G1 | {objective1} | {criteria} | ✅ / ❌ |
| G2 | {objective2} | {criteria} | ✅ / ❌ |

### 1.3 Scope

| Dimension | Scope |
|-----------|-------|
| Datasets | {dataset names} |
| Models | {model list} |
| Metrics | {metric list} |

---

## 2. Experiment Design

### 2.1 Experiment Matrix

| Exp ID | Dataset | Model | Config | Status |
|--------|---------|-------|--------|--------|
| EXP-001 | EmotionTalk | AGCN | baseline | ✅ Done |
| EXP-002 | EmotionTalk | ST-GCN | baseline | ✅ Done |
| EXP-003 | EmotionTalk | AGCN | upper_body | 🔄 Running |

### 2.2 Metrics

| Metric | Method | Target | Description |
|--------|--------|--------|-------------|
| ACC | accuracy_score | >55% | Accuracy |
| Macro-F1 | f1_score(macro) | >50% | Macro F1 |
| UAR | balanced_accuracy | >50% | Unweighted Avg Recall |
| Neutral Recall | recall(neu) | >60% | Neutral class recall |

---

## 3. Results

### 3.1 Main Comparison

| Model | Dataset | ACC | Macro-F1 | UAR | Neutral Recall | Time |
|-------|---------|-----|----------|-----|----------------|------|
| AGCN | EmotionTalk | 0.6234 | 0.5678 | 0.5892 | 0.6789 | 2h 15min |
| ST-GCN | EmotionTalk | 0.5892 | 0.5345 | 0.5567 | 0.6456 | 1h 45min |
| BiLSTM | EmotionTalk | 0.5567 | 0.5012 | 0.5234 | 0.6123 | 1h 30min |
| CTR-GCN | EmotionTalk | 0.6345 | 0.5789 | 0.6012 | 0.6901 | 2h 30min |
| **IEMOCAP AGCN** | IEMOCAP | 0.4518 | 0.3737 | 0.4701 | 0.3123 | 1h 20min |

### 3.2 Visualization

```
ACC Comparison:
AGCN      ████████████████████████████████ 62.3%
CTR-GCN   █████████████████████████████████ 63.5%
ST-GCN    ██████████████████████████████ 58.9%
BiLSTM    ████████████████████████████ 55.7%
IEMOCAP   ██████████████████████ 45.2%
```

### 3.3 Ablation Study

| Subset | Joints | ACC | Neutral Recall | Visibility |
|--------|--------|-----|----------------|------------|
| full | 33 | 0.6234 | 0.6789 | 0.692 |
| upper_body | 12 | 0.6012 | 0.6567 | 0.787 |
| upper_body_no_hands | 6 | 0.5789 | 0.6345 | 0.881 |
| head_only | 11 | 0.5234 | 0.5892 | 0.980 |

### 3.4 Conservative Classifier

| Strategy | tau | delta | Neutral Precision | Neutral Recall | Coverage |
|----------|-----|-------|-------------------|----------------|----------|
| Original 4-class | - | - | 0.72 | 0.68 | 100% |
| Conservative | 0.6 | 0.15 | 0.82 | 0.62 | 78% |
| Conservative | 0.7 | 0.20 | 0.87 | 0.53 | 65% |

---

## 4. Analysis

### 4.1 Key Findings

1. **EmotionTalk significantly outperforms IEMOCAP**
   - ACC improvement: 62.3% vs 45.2% (+17.1%)
   - Neutral Recall improvement: 67.9% vs 31.2% (+36.7%)
   - Reason: Better scene matching, more neutral samples

2. **CTR-GCN performs best**
   - ACC: 63.5%, Neutral Recall: 69.0%
   - But longest training time (2h 30min)

3. **Upper body subset shows acceptable degradation**
   - upper_body: ACC -2.2%, Neutral Recall -2.2%
   - But visibility +13.7%, better for real scenarios

4. **Conservative classifier effectively improves Neutral Precision**
   - tau=0.6: Precision 72% → 82%
   - Trade-off: Recall 68% → 62%

### 4.2 Statistical Significance

| Comparison | p-value | Significant | Notes |
|------------|---------|-------------|-------|
| AGCN vs BiLSTM | 0.0023 | ** | Highly significant |
| AGCN vs ST-GCN | 0.0456 | * | Significant |
| EmotionTalk vs IEMOCAP | 0.0001 | *** | Extremely significant |

### 4.3 Error Analysis

**Major Error Types**:

1. **ang → neu misclassification** (78 cases)
   - Cause: Small angry gestures in sitting posture
   - Solution: Add more sitting angry samples

2. **neu → hap misclassification** (190 cases)
   - Cause: Slight smiles misclassified as happy
   - Solution: Adjust neutral/happy boundary

3. **sad → neu misclassification** (32 cases)
   - Cause: Sad motion similar to neutral
   - Solution: Increase sad sample diversity

---

## 5. Conclusions

### 5.1 Objective Achievement

| Objective | Target | Actual | Achieved |
|-----------|--------|--------|----------|
| Neutral Recall > 60% | 60% | 67.9% | ✅ |
| ACC > 55% | 55% | 62.3% | ✅ |
| Macro-F1 > 50% | 50% | 56.8% | ✅ |

### 5.2 Main Conclusions

1. ✅ EmotionTalk dataset is suitable for sitting upper-body scenarios
2. ✅ CTR-GCN is the optimal backbone
3. ✅ Upper body subset has acceptable performance
4. ✅ Conservative classifier improves Neutral Precision

### 5.3 Practical Recommendations

| Scenario | Recommended Config | Expected Performance |
|----------|-------------------|---------------------|
| Sitting upper-body (hands visible) | AGCN + upper_body | ACC ~60% |
| Sitting upper-body (hands hidden) | AGCN + upper_body_no_hands | ACC ~58% |
| High Neutral accuracy needed | AGCN + conservative (tau=0.6) | Neutral Precision ~82% |

---

## 6. Future Work

### 6.1 Short-term Tasks

| Task | Priority | Est. Time | Owner |
|------|----------|-----------|-------|
| Real camera test | High | 1 day | - |
| Model lightweight | Medium | 2 days | - |
| Deployment optimization | Medium | 3 days | - |

### 6.2 Long-term Plans

| Plan | Timeline | Description |
|------|----------|-------------|
| Multimodal fusion | 2 weeks | Fuse with face, audio |
| Incremental learning | 1 month | Support new scene adaptation |
| Edge deployment | 2 months | Optimize inference speed |

---

## 7. References

1. {reference1}
2. {reference2}
3. {reference3}

---

## 8. Appendices

### 8.1 Experiment List

| Exp ID | Experiment Name | Status | Log Link |
|--------|-----------------|--------|----------|
| EXP-001 | AGCN Baseline | ✅ | [link] |
| EXP-002 | ST-GCN Baseline | ✅ | [link] |
| EXP-003 | Ablation Study | 🔄 | [link] |

### 8.2 Output Files

| File | Path | Description |
|------|------|-------------|
| Logs | experiments/pose/emotiontalk/logs/ | All experiment logs |
| Models | experiments/pose/emotiontalk/models/ | All models |
| Evaluation | experiments/pose/emotiontalk/eval/ | All evaluation results |

### 8.3 Change Log

| Version | Date | Changes | Author |
|---------|------|---------|--------|
| v1.0 | {date} | Initial version | - |
