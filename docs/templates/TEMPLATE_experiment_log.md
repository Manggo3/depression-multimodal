# Experiment Log Template

## Document Info

| Item | Content |
|------|---------|
| **Experiment ID** | EXP-{MODALITY}-{YYYYMMDD}-{SEQ} |
| **Experiment Name** | {Experiment Name} |
| **Executed** | {YYYY-MM-DD HH:MM:SS} |
| **Executor** | {Name} |
| **Status** | In Progress / Success / Failed / Cancelled |

---

## 1. Environment

### 1.1 Hardware

| Item | Config |
|------|--------|
| CPU | {model} |
| GPU | {model} |
| Memory | {capacity} |
| VRAM | {capacity} |
| Disk | {capacity/type} |

### 1.2 Software

| Item | Version |
|------|---------|
| OS | {os} |
| Python | {version} |
| PyTorch | {version} |
| CUDA | {version} |
| cuDNN | {version} |

### 1.3 Dependencies

```
torch==2.0.1
torch-geometric==2.3.0
numpy==1.24.0
pandas==2.0.0
scikit-learn==1.3.0
```

---

## 2. Parameters

### 2.1 Command Line

```bash
python src/pose/models/train_agcn.py \
  --manifest-csv experiments/pose/data/emotiontalk_skeleton/skeleton_manifest.csv \
  --out-dir experiments/pose/emotiontalk/agcn \
  --seq-len 96 \
  --epochs 20 \
  --batch-size 16 \
  --lr 3e-4 \
  --seed 42
```

### 2.2 Config File

```json
{
  "model": "AGCN",
  "dataset": "EmotionTalk",
  "seq_len": 96,
  "epochs": 20,
  "batch_size": 16,
  "learning_rate": 3e-4,
  "seed": 42,
  "num_joints": 33,
  "in_channels": 4,
  "num_classes": 4
}
```

---

## 3. Execution Process

### 3.1 Timeline

| Time | Event | Duration | Notes |
|------|-------|----------|-------|
| {time} | Started | - | - |
| {time} | Data loaded | {dur} | {count} samples |
| {time} | Model initialized | {dur} | Params: {M} |
| {time} | Epoch 1/20 done | {dur} | loss={x}, acc={x} |
| ... | ... | ... | ... |
| {time} | Training done | {dur} | best_epoch={N} |

### 3.2 Training Log

```
Epoch 1/20 [train]: loss=1.2345, acc=0.4521, f1=0.3892, time=25.3s
Epoch 1/20 [val]:   loss=1.1234, acc=0.4821, f1=0.4123, uar=0.4567
Epoch 2/20 [train]: loss=1.1234, acc=0.4892, f1=0.4234, time=25.1s
Epoch 2/20 [val]:   loss=1.0123, acc=0.5123, f1=0.4567, uar=0.4892
...
Epoch 15/20 [val]:  loss=0.8765, acc=0.6234, f1=0.5678, uar=0.5892  [BEST]
```

### 3.3 Resource Usage

| Metric | Peak | Average |
|--------|------|---------|
| GPU Memory | {x} GB | {x} GB |
| GPU Util | {x}% | {x}% |
| CPU Util | {x}% | {x}% |
| Training Time | - | {x}h {x}min |

---

## 4. Results Summary

### 4.1 Best Model

| Item | Value |
|------|-------|
| Best Epoch | {N} |
| Model Path | `{path}` |
| Model Size | {x} MB |

### 4.2 Main Metrics

| Metric | Train | Val | Test |
|--------|-------|-----|------|
| **ACC** | {x} | {x} | {x} |
| **Macro-F1** | {x} | {x} | {x} |
| **UAR** | {x} | {x} | {x} |
| **Neutral Recall** | {x} | {x} | {x} |

### 4.3 Per-class Metrics

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| ang | {x} | {x} | {x} | {x} |
| sad | {x} | {x} | {x} | {x} |
| neu | {x} | {x} | {x} | {x} |
| hap | {x} | {x} | {x} | {x} |
| **Macro Avg** | {x} | {x} | {x} | {x} |

### 4.4 Confusion Matrix

```
          Predicted
          ang  sad  neu  hap
Actual
ang        -    -    -    -
sad        -    -    -    -
neu        -    -    -    -
hap        -    -    -    -
```

---

## 5. Issues & Solutions

| Issue | Impact | Solution | Result |
|-------|--------|----------|--------|
| {issue} | {impact} | {solution} | {result} |

---

## 6. Conclusions

### 6.1 Summary

{Summarize experiment results}

### 6.2 Recommendations

1. {recommendation1}
2. {recommendation2}

### 6.3 Next Steps

| Experiment | Purpose | Priority |
|------------|---------|----------|
| {exp1} | {purpose} | High |

---

## 7. Attachments

### 7.1 Output Files

| File | Path | Size | Description |
|------|------|------|-------------|
| best_model.pt | {path} | {size} | Best model |
| history.csv | {path} | {size} | Training history |
| metrics.csv | {path} | {size} | Evaluation metrics |

### 7.2 Related Documents

- Experiment Plan: [EXP-POSE-20260701-001_plan.md](EXP-POSE-20260701-001_plan.md)

---

## 8. Change Log

| Version | Date | Changes | Author |
|---------|------|---------|--------|
| v1.0 | {date} | Initial version | - |
