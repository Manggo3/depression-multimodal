# Multimodal Finetuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a realistic fine-tuning path for `audio / face / pose` so the project can either move materially closer to the advisor targets or produce evidence-backed upper bounds with reproducible experiments.

**Architecture:** Prioritize `audio` first because it has the best chance to benefit from supervised fine-tuning, implement `face` as frame-level fine-tuning plus utterance aggregation, and keep `pose` on the existing warm-start / external-transfer backbone instead of replacing it with a new model family. All new training code should read existing manifests directly and write metrics into `experiments/`.

**Tech Stack:** Python, PyTorch, torchaudio, transformers, existing CSV manifests, existing pose training scripts.

---

## File Structure

- Create: `src/audio/train_audio_classifier.py`
  - Supervised fine-tuning entry for HF-style audio classifiers on existing 4-class manifests.
- Create: `src/audio/eval_audio_classifier.py`
  - Offline evaluation entry for fine-tuned audio checkpoints on test manifests.
- Create: `scripts/benchmark/run_audio_finetune_experiment.py`
  - One-command runner for EmotionTalk training + EmotionTalk/CSEMOTIONS evaluation.
- Create: `src/face/train_face_classifier.py`
  - Frame-level fine-tuning for FER2013 and EmotionTalk manifests.
- Create: `src/face/eval_face_classifier.py`
  - Frame-level evaluation with output compatible with later utterance aggregation.
- Create: `scripts/benchmark/run_face_finetune_experiment.py`
  - One-command runner for FER2013 pretrain/fine-tune and EmotionTalk evaluation.
- Modify: `docs/导师意见响应_模态达标与适配性审查.md`
  - Add fine-tuning roadmap and realistic target bands.
- Modify: `docs/项目概览.md`
  - Add fine-tuning phase index.
- Reuse: `src/pose/models/train_agcn.py`
- Reuse: `src/pose/models/train_ctrgcn.py`
- Reuse: `scripts/benchmark/run_pose_external_transfer_pipeline.py`
- Reuse: `scripts/benchmark/run_pose_transfer_repeated_seed.py`

---

### Task 1: Audio Fine-Tuning Baseline

**Files:**
- Create: `src/audio/train_audio_classifier.py`
- Create: `src/audio/eval_audio_classifier.py`
- Create: `scripts/benchmark/run_audio_finetune_experiment.py`
- Test: `datasets/emotiontalk/manifests/audio_emotiontalk_4class_train.csv`
- Test: `datasets/emotiontalk/manifests/audio_emotiontalk_4class_val.csv`
- Test: `datasets/emotiontalk/manifests/audio_emotiontalk_4class_test.csv`
- Test: `datasets/csemotions/manifests/audio_csemotions_4class_test.csv`

- [ ] **Step 1: Implement manifest reader and dataset for wav loading**

Use `wav_path`, `label_eval`, and `utt_id` from the existing manifests. Support resampling to the feature extractor sample rate and mono conversion.

- [ ] **Step 2: Implement supervised fine-tune entry**

Train `AutoModelForAudioClassification` with:
- explicit `train/val` manifests
- class weights
- best-checkpoint selection by `val_macro_f1`
- outputs:
  - `history.csv`
  - `label_mapping.json`
  - `best_checkpoint/`

- [ ] **Step 3: Implement standalone evaluation entry**

Evaluate a saved checkpoint on any manifest and export:
- `metrics.csv`
- `predictions.csv`
- `confusion_matrix.csv`

- [ ] **Step 4: Implement one-command benchmark runner**

Run:
1. EmotionTalk train
2. EmotionTalk test eval
3. CSEMOTIONS test eval

Default initial model:
- `superb/wav2vec2-base-superb-er`

Optional follow-up model:
- `facebook/wav2vec2-base`

- [ ] **Step 5: Smoke test the pipeline**

Run a short capped experiment first:

```powershell
D:\Software\Anaconda3\envs\lq_multiEmo\python.exe scripts\benchmark\run_audio_finetune_experiment.py --max-train-samples 64 --max-val-samples 32 --max-test-samples 64 --epochs 1
```

- [ ] **Step 6: Commit**

```bash
git add src/audio/train_audio_classifier.py src/audio/eval_audio_classifier.py scripts/benchmark/run_audio_finetune_experiment.py
git commit -m "feat: add audio fine-tuning pipeline"
```

### Task 2: Face Fine-Tuning Baseline

**Files:**
- Create: `src/face/train_face_classifier.py`
- Create: `src/face/eval_face_classifier.py`
- Create: `scripts/benchmark/run_face_finetune_experiment.py`
- Test: `datasets/fer2013/manifests/face_fer2013_train.csv`
- Test: `datasets/fer2013/manifests/face_fer2013_val.csv`
- Test: `datasets/fer2013/manifests/face_fer2013_test.csv`
- Test: `datasets/emotiontalk/manifests/face_emotiontalk_4class_train.csv`
- Test: `datasets/emotiontalk/manifests/face_emotiontalk_4class_val.csv`
- Test: `datasets/emotiontalk/manifests/face_emotiontalk_4class_test.csv`

- [ ] **Step 1: Implement frame dataset and label mapping**

Support:
- FER2013 7-class direct training
- EmotionTalk 4-class direct training

- [ ] **Step 2: Implement frame-level fine-tuning**

Train a HF image classifier or timm backbone with:
- optional freeze/unfreeze stages
- best checkpoint by `val_macro_f1`
- class weights

- [ ] **Step 3: Implement frame-level evaluation and export**

Export frame predictions in a format that can later be aggregated to utterance level.

- [ ] **Step 4: Implement runner with two modes**

Modes:
1. FER2013 supervised fine-tune only
2. FER2013 pretrain checkpoint -> EmotionTalk fine-tune

- [ ] **Step 5: Smoke test**

Run a small capped subset before full training.

- [ ] **Step 6: Commit**

```bash
git add src/face/train_face_classifier.py src/face/eval_face_classifier.py scripts/benchmark/run_face_finetune_experiment.py
git commit -m "feat: add face fine-tuning pipeline"
```

### Task 3: Pose Transfer-Finetuning Mainline

**Files:**
- Reuse: `scripts/benchmark/run_pose_external_transfer_pipeline.py`
- Reuse: `scripts/benchmark/run_pose_transfer_repeated_seed.py`
- Modify: `docs/导师意见响应_模态达标与适配性审查.md`
- Modify: `docs/项目概览.md`

- [ ] **Step 1: Freeze the mainline recommendation**

Document:
- current benchmark best = `AGCN`
- transfer backbone priority = `CTR-GCN`

- [ ] **Step 2: Define the next real source-data targets**

Priority:
1. `BEAT`
2. `iMiGUE`
3. additional conversational gesture corpora if accessible

- [ ] **Step 3: Re-run repeated-seed transfer whenever a new source is available**

Always compare:
- scratch
- warm-start
- `val_uar` selection
- `val_macro_f1` selection

- [ ] **Step 4: Commit documentation refresh**

```bash
git add docs/导师意见响应_模态达标与适配性审查.md docs/项目概览.md
git commit -m "docs: formalize pose transfer finetuning roadmap"
```

## Self-Review

- Spec coverage:
  - Face fine-tuning path: covered by Task 2
  - Audio fine-tuning path: covered by Task 1
  - Pose continued improvement with data-fit review: covered by Task 3
  - Documentation updates: covered by Tasks 1-3 outputs and docs changes
- Placeholder scan:
  - No `TODO` / `TBD` placeholders retained
- Type consistency:
  - `train_audio_classifier.py` / `eval_audio_classifier.py` share manifest field assumptions
  - `train_face_classifier.py` / `eval_face_classifier.py` share frame-level prediction contract

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-06-21-multimodal-finetuning.md`. Two execution options:

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

This run is continuing with **Inline Execution** and starts from **Task 1: Audio Fine-Tuning Baseline**.
