# Text Module

## Goal
- Run Chinese text emotion inference.
- Fine-tune a text classifier on emotion datasets.
- Reuse the same training chain on project text such as `IEMOCAP Session5`.

## Main Scripts
- Inference: `src/text/text.py`
- Benchmark: `src/text/benchmark_text_model.py`
- Fine-tune: `src/text/train_text_classifier.py`
- Evaluate: `src/text/eval_text_classifier.py`

## Input Format
Use `.csv` or `.jsonl` with at least these fields:

```text
text,label
我今天有点焦虑,sad
我现在很生气,ang
```

Defaults:
- text column: `text`
- label column: `label`

## Built-in Label Mapping
The training and evaluation scripts support `--label-scheme iemocap4`.

This built-in mapping keeps:
- `ang -> ang`
- `hap -> hap`
- `exc -> hap`
- `neu -> neu`
- `sad -> sad`
- `fru -> ang`

This built-in mapping drops:
- `fea`
- `sur`
- `dis`
- `oth`
- `xxx`

## Common Commands
### 1. Inference

```bash
python src/text/text.py --text "我今天有点焦虑"
python src/text/text.py --realtime
```

### 2. Benchmark existing text models

```bash
python src/text/benchmark_text_model.py --data datasets/iemocap/manifests/text_session5.csv --text-col text --label-col label --out-dir experiments/text/benchmark_session5
```

### 3. Fine-tune on one file with automatic split

```bash
python src/text/train_text_classifier.py --data-path datasets/iemocap/manifests/text_session5.csv --text-col text --label-col label --label-scheme iemocap4 --model-id IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment --out-dir experiments/text/session5_erlangshen_ft --epochs 4 --batch-size 16 --lr 2e-5 --val-ratio 0.2 --use-class-weights
```

### 4. Fine-tune on explicit train and val files

```bash
python src/text/train_text_classifier.py --train-path path/to/train.csv --val-path path/to/val.csv --text-col text --label-col label --model-id IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment --out-dir experiments/text/custom_emotion_ft --epochs 4 --batch-size 16 --lr 2e-5
```

### 5. Evaluate a fine-tuned checkpoint

```bash
python src/text/eval_text_classifier.py --data-path datasets/iemocap/manifests/text_session5.csv --text-col text --label-col label --label-scheme iemocap4 --checkpoint experiments/text/session5_erlangshen_ft/best_model --out-dir experiments/text/session5_erlangshen_ft/eval
```

## Outputs
Fine-tuning saves:
- `best_model/`
- `history.csv`
- `best_metrics.json`
- `label_mapping.json`
- `train_rows.csv`
- `val_rows.csv`

Evaluation saves:
- `metrics.csv`
- `predictions.csv`
- `confusion_matrix.csv`

## Recommended Next Step
Start with `IEMOCAP Session5` text first, because the manifest already exists:
- `datasets/iemocap/manifests/text_session5.csv`

After the pipeline is stable, reuse the same script on Chinese emotion datasets and then mix in your project text for a final domain-adapted model.
