# 4模态 API 封装交付版

这个目录用于给项目同事直接接入四模态情绪识别 API。

当前交付的是一个统一服务：
- `api_server.py`

服务内部按需懒加载 4 个模态模型：
- 文本：`/api/v1/text/infer`
- 语音：`/api/v1/audio/infer`
- 面部：`/api/v1/emotion-recognition/frame-infer`
- 姿态：`/api/v1/pose/frame-infer`

## 1. 目录结构

```text
4模态api封装交付版/
  api_server.py
  requirements.txt
  text/
    infer_text.py
    model.onnx
    labels.json
    tokenizer/
  audio/
    infer_audio.py
    model.onnx
    labels.json
    preprocessor/
  face/
    infer_face.py
    model.onnx
  pose/
    infer_pose.py
    model.onnx
    labels.json
```

## 2. 环境安装

建议单独创建 Python 3.10 环境，然后安装：

```bash
pip install -r requirements.txt
```

说明：
- `text/tokenizer/` 是文本推理必需文件，不能省。
- `audio/preprocessor/` 是语音推理必需文件，不能省。
- `face` 没有单独的 `labels.json`，标签映射已经内置在 `face/infer_face.py` 中。

## 3. 服务启动

在当前目录下执行：

```bash
uvicorn api_server:app --host 0.0.0.0 --port 8000
```

健康检查：

```bash
GET /health
```

## 4. 统一返回格式

四个模态接口都返回同一层 HTTP 包装：

```json
{
  "code": 0,
  "message": "ok",
  "data": {
    "result": {}
  },
  "request_id": "req-text-1234567890ab",
  "timestamp": "2026-04-11T20:30:00+08:00"
}
```

其中真正的模态结果位于：

```json
data.result
```

## 5. 路由说明

### 5.1 文本

路由：

```text
POST /api/v1/text/infer
```

请求体：

```json
{
  "text": "我今天状态不太好",
  "session_id": "demo-session",
  "frame_id": "text-001",
  "timestamp": "2026-04-11T20:30:00+08:00"
}
```

结果示例：

```json
{
  "modality": "text",
  "label": "negative",
  "score": 0.91,
  "extra": {
    "text": "我今天状态不太好"
  },
  "timestamp": "2026-04-11 20:30:00"
}
```

标签：
- `positive`
- `negative`

### 5.2 语音

路由：

```text
POST /api/v1/audio/infer
```

请求体：

```json
{
  "audio_base64": "BASE64_AUDIO_BYTES",
  "audio_format": "wav",
  "sampling_rate": 16000,
  "session_id": "demo-session",
  "frame_id": "audio-001",
  "timestamp": "2026-04-11T20:30:00+08:00"
}
```

说明：
- `audio_format` 当前支持：`wav`、`flac`、`ogg`、`pcm_f32le`
- 当 `audio_format=pcm_f32le` 时，必须提供 `sampling_rate`
- 服务内部会统一转成单声道 `16kHz`

结果示例：

```json
{
  "modality": "audio",
  "label": "sad",
  "score": 0.73,
  "extra": {
    "topk": [
      ["sad", 0.73],
      ["neutral", 0.18],
      ["angry", 0.06],
      ["happy", 0.03]
    ]
  },
  "timestamp": "2026-04-11 20:30:00"
}
```

标签：
- `angry`
- `happy`
- `neutral`
- `sad`

### 5.3 面部

路由：

```text
POST /api/v1/emotion-recognition/frame-infer
```

请求体：

```json
{
  "image_base64": "BASE64_IMAGE_BYTES",
  "image_format": "jpg",
  "session_id": "demo-session",
  "frame_id": "face-001",
  "timestamp": "2026-04-11T20:30:00+08:00"
}
```

结果示例：

```json
{
  "status": "ok",
  "modality": "face",
  "dominant_emotion": "happy",
  "dominant_emotion_zh": "高兴",
  "confidence": 0.88,
  "scores": {
    "angry": 0.01,
    "disgust": 0.00,
    "fear": 0.01,
    "happy": 0.88,
    "sad": 0.03,
    "surprised": 0.05,
    "neutral": 0.02
  }
}
```

无人脸时返回：

```json
{
  "status": "no_face",
  "modality": "face",
  "dominant_emotion": "neutral",
  "dominant_emotion_zh": "中性",
  "confidence": 0.0,
  "scores": {}
}
```

标签：
- `angry`
- `disgust`
- `fear`
- `happy`
- `sad`
- `surprised`
- `neutral`

### 5.4 姿态

路由：

```text
POST /api/v1/pose/frame-infer
```

请求体：

```json
{
  "image_base64": "BASE64_IMAGE_BYTES",
  "image_format": "jpg",
  "session_id": "demo-session",
  "frame_id": "pose-001",
  "timestamp": "2026-04-11T20:30:00+08:00"
}
```

说明：
- 姿态接口输入的是单帧图像，不是骨骼点。
- 服务内部流程为：图像帧 -> MediaPipe 33点 -> shared21 -> ONNX 模型
- 同一个人/同一段连续视频，请保持 `session_id` 一致
- 因为姿态识别使用时序缓冲，前几帧可能返回 `collecting`

结果示例：

```json
{
  "modality": "pose",
  "label": "sad",
  "score": 0.64,
  "extra": {
    "confidences": {
      "ang": 0.08,
      "sad": 0.64,
      "neu": 0.18,
      "hap": 0.10
    },
    "num_frames": 32,
    "frames": 32,
    "adapter": "mediapipe33_to_shared21_joint_mapping"
  },
  "timestamp": "2026-04-11 20:30:00"
}
```

无人体姿态时返回：

```json
{
  "status": "no_pose",
  "modality": "pose",
  "label": "no_pose",
  "score": 0.0,
  "extra": {},
  "timestamp": "2026-04-11T20:30:00+08:00"
}
```

姿态标签：
- `ang`
- `sad`
- `neu`
- `hap`

## 6. 交付说明

如果只需要让同事启动并调用 API，这个目录下的以下内容必须保留：

- `api_server.py`
- `requirements.txt`
- `text/`
- `audio/`
- `face/`
- `pose/`

不建议删除：
- `text/tokenizer/`
- `audio/preprocessor/`

## 7. 备注

- 当前是统一 API 服务，多路由懒加载，不会在服务启动时一次性加载所有模型。
- 若后续部署到 GPU 或 TensorRT 环境，可在各模态 `build_runtime_engine(..., providers=[...])` 处扩展 provider 配置。
