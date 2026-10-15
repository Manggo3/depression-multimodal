# 运行依赖参考

本文件只记录原模型运行时所需的主要组件，不是可直接用于所有 Jetson 的锁版本安装文件。Jetson 上的 PyTorch、ONNX Runtime、CUDA 和 TensorRT 必须与 JetPack 匹配。

## 通用

- Python 3
- NumPy
- PyTorch

## Text

- Transformers
- Safetensors
- SentencePiece

## Audio

- FunASR
- ModelScope
- SoundFile
- 16 kHz 单声道音频输入

## Face

- 标准 ViT：Transformers、Safetensors、Pillow
- ONNX 工程候选：OpenCV、ONNX Runtime 或 TensorRT
- HSEmotion 工程候选：hsemotion、timm、PyTorch、OpenCV

## Pose

- PyTorch
- NumPy
- 与 checkpoint 一致的 21 关节、4 通道、96 帧输入预处理

## Jetson 注意事项

1. 不要直接执行桌面环境中的 `pip freeze` 安装清单。
2. 优先使用 NVIDIA 为目标 JetPack 提供的 PyTorch wheel。
3. TensorRT engine 必须在匹配的 Jetson/JetPack 环境重新构建。
4. INT8 量化需要有代表性的校准数据；没有校准集时先使用 FP16。
5. Text 与 Audio 不应默认同时常驻显存，需根据板卡内存决定串行加载、CPU/GPU 分层或轻量模型替换。
