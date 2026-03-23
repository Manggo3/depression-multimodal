# 环境说明

建议为不同模态使用独立 Conda 环境。

- pose: `mediapipe`, `opencv-python`, `torch`
- audio: `torch`, `torchaudio`, `transformers`, `funasr`, `soundfile`
- text: `torch`, `transformers`
- face: `onnxruntime`, `opencv-python`

如使用 GPU，请安装与 CUDA 匹配的 PyTorch 版本。
