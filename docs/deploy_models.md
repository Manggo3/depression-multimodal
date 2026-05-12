# Deploy Models

This project provides a unified export path for the selected multimodal models.

## Goal
- Save the chosen models into one portable folder.
- Copy that folder to another NVIDIA board and run inference there.
- Focus on inference only, not training reproducibility.

## Export Command

```bash
python scripts/export_deploy_assets.py --out-dir deploy_models
```

Default export content:
- text: `IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment`
- audio: `superb/wav2vec2-base-superb-er`
- face: `src/face/fer_resnet18.onnx`
- pose deploy model: `experiments/pose/session5_emotion_stgcn_session5/best_model.pt`
- pose research best: `BiLSTM + ST-GCN + stacking`

## Output Layout

```text
deploy_models/
  model_registry.json
  text/
    model/
    infer_text.py
    labels.json
    meta.json
  audio/
    model/
    infer_audio.py
    labels.json
    meta.json
  face/
    model.onnx
    infer_face.py
    labels.json
    meta.json
  pose/
    extract/
      infer_pose_extract.py
      pose_config.json
    emotion/
      deploy_fusion/
        fusion_model.pt
        infer_pose_emotion.py
        meta.json
      research_best/
        bilstm_best_model.pt
        stgcn_best_model.pt
        stacking_model.pt
        meta.json
```

## What To Copy To Another Board

Minimum recommendation:
- `deploy_models/text`
- `deploy_models/audio`
- `deploy_models/face`
- `deploy_models/pose/extract`
- `deploy_models/pose/emotion/deploy_fusion`

If you also want to keep the research-best pose package, copy:
- `deploy_models/pose/emotion/research_best`

## Runtime Suggestion

For another NVIDIA board:
- text/audio: run from local HuggingFace model directory
- face: run the ONNX model directly
- pose extract: run MediaPipe
- pose emotion: run the single packaged fusion checkpoint

## Example Commands

### Text

```bash
python deploy_models/text/infer_text.py --model-id deploy_models/text/model --text "我今天很难过"
```

### Audio

```bash
python deploy_models/audio/infer_audio.py --model-id deploy_models/audio/model --audio-file path/to/test.wav
```

### Face

```bash
python deploy_models/face/infer_face.py --model-path deploy_models/face/model.onnx --input-path path/to/face.jpg --show
```

### Pose Extract

```bash
python deploy_models/pose/extract/infer_pose_extract.py --input-path path/to/video.mp4 --show
```

### Pose Emotion

```bash
python deploy_models/pose/emotion/deploy_fusion/infer_pose_emotion.py --checkpoint deploy_models/pose/emotion/deploy_fusion/fusion_model.pt --seq-path path/to/sample.npz
```

## Notes
- The pose deployment package now saves one packaged fusion checkpoint so deployment only needs one `.pt` file.
- The research-best package is still saved for reference and offline analysis.
