# Experiment Plan Template

## Document Info

| Item | Content |
|------|---------|
| **Plan ID** | EXP-{MODALITY}-{YYYYMMDD}-{SEQ} |
| **Plan Name** | {Experiment Name} |
| **Created** | {YYYY-MM-DD} |
| **Owner** | {Name} |
| **Status** | Draft / Pending / In Progress / Completed / Abandoned |

---

## 1. Background

### 1.1 Problem Statement

{Describe the current problem or hypothesis to validate}

### 1.2 Objectives

{Define experiment objectives using SMART principle}

### 1.3 Expected Outcomes

| Type | Content |
|------|---------|
| Model File | {best_model.pt path} |
| Report | {report.md path} |
| Conclusion | {One-sentence summary} |

---

## 2. Experiment Design

### 2.1 Dataset

| Dataset | Version | Samples | Labels | Path |
|---------|---------|---------|--------|------|
| {name} | {v1.0} | {count} | {labels} | {path} |

**Data Split**:

| Split | Samples | Ratio |
|-------|---------|-------|
| Train | - | - |
| Val | - | - |
| Test | - | - |

**Label Distribution**:

| Label | Train | Val | Test | Total |
|-------|-------|-----|------|-------|
| - | - | - | - | - |

### 2.2 Model Architecture

| Component | Config |
|-----------|--------|
| Backbone | {model name} |
| Input Dim | {C, T, V, M} |
| Hidden | {config} |
| Output Dim | {num_classes} |
| Params | {M} |

### 2.3 Hyperparameters

```yaml
# Training
epochs: 20
batch_size: 16
learning_rate: 3e-4
optimizer: Adam
scheduler: CosineAnnealingLR
weight_decay: 1e-4

# Data
seq_len: 96
target_fps: 15
num_joints: 33

# Regularization
dropout: 0.3
label_smoothing: 0.1

# Seed
seed: 42
```

### 2.4 Variables

| Type | Name | Range | Description |
|------|------|-------|-------------|
| Independent | {var1} | {range} | {desc} |
| Dependent | {metric1} | - | {desc} |
| Control | {var1} | {fixed} | {desc} |

---

## 3. Implementation Steps

### 3.1 Data Preparation

```bash
# Step 1: {description}
python {script} --{param} {value}
```

**Output**: {expected output files}

### 3.2 Model Training

```bash
# Step 2: Training
python src/pose/models/train_{backbone}.py \
  --manifest-csv {path} \
  --out-dir {path} \
  --seq-len 96 \
  --epochs 20 \
  --batch-size 16 \
  --seed 42
```

**Output**:
- `{out_dir}/best_model.pt`
- `{out_dir}/history.csv`
- `{out_dir}/config.json`

### 3.3 Model Evaluation

```bash
# Step 3: Evaluation
python src/pose/eval/eval_{backbone}.py \
  --checkpoint {path} \
  --manifest-csv {path} \
  --out-dir {path}
```

**Output**:
- `{out_dir}/metrics.csv`
- `{out_dir}/confusion_matrix.csv`
- `{out_dir}/per_class_metrics.csv`

---

## 4. Metrics

### 4.1 Primary Metrics

| Metric | Formula | Target | Priority |
|--------|---------|--------|----------|
| ACC | correct / total | >55% | ⭐⭐ |
| Macro-F1 | mean(F1_i) | >50% | ⭐⭐⭐ |
| UAR | mean(Recall_i) | >50% | ⭐⭐⭐ |
| Neutral Recall | TN / (TN + FP) | >60% | ⭐⭐⭐⭐⭐ |

### 4.2 Secondary Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| Per-class F1 | F1 per class | - |
| Confusion Matrix | Confusion matrix | - |
| Training Time | Duration | <2h |
| GPU Memory | VRAM usage | <4GB |

---

## 5. Risk Assessment

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| Overfitting | Medium | High | Early stopping, dropout |
| Insufficient Data | Low | Medium | Data augmentation |

---

## 6. Approval

| Step | Owner | Date | Sign |
|------|-------|------|------|
| Plan Written | - | - | - |
| Plan Reviewed | - | - | - |
| Experiment Executed | - | - | - |
| Results Reviewed | - | - | - |

---

## 7. Change Log

| Version | Date | Changes | Author |
|---------|------|---------|--------|
| v1.0 | - | Initial version | - |
