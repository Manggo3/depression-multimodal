# deploy_onnx 接口说明

`deploy_onnx/` 是交给团队直接接入的 ONNX 推理接口目录。

团队只需要关注这 4 个标准入口：
- `text/infer_text.py`
- `audio/infer_audio.py`
- `face/infer_face.py`
- `pose/infer_pose.py`

根目录下的 `test_multimodal_demo.py` 只是四模态联调演示脚本，不是业务系统必须调用的核心入口。

## 1. 目录结构

```text
deploy_onnx/
  README.md
  test_multimodal_demo.py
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

## 2. 统一返回结构

四个接口都建议返回同一套结构：

```json
{
  "modality": "text",
  "label": "negative",
  "score": 0.91,
  "extra": {},
  "timestamp": "2026-03-24 12:00:00"
}
```

字段说明：
- `modality`：模态名
- `label`：最终类别
- `score`：主类别分数
- `extra`：补充信息，例如 `topk`、`confidences`、`num_frames`
- `timestamp`：结果时间

## 3. 最简接入规则

- 文本：`build_runtime_engine(...)` 初始化，`predict_text(...)` 推理
- 语音：`build_runtime_engine(...)` 初始化，`predict_audio(...)` 推理
- 面部：`build_runtime_engine(...)` 初始化，`infer_image(...)` 推理
- 姿态：
  - 序列输入：`build_runtime_engine(...)` 初始化，`predict_sequence(...)` 推理
  - 实时视频输入：`build_runtime_engine(...)` 初始化，`predict_frame(...)` 推理，结束时 `close_runtime_engine(...)`

如果团队需要在 NVIDIA 板子上改成 GPU/TensorRT Provider，可在 `build_runtime_engine(..., providers=[...])` 中传入 ONNX Runtime Provider 列表；默认使用 `CPUExecutionProvider`。

## 4. 文本

路径：
- `deploy_onnx/text/infer_text.py`
- `deploy_onnx/text/model.onnx`
- `deploy_onnx/text/labels.json`
- `deploy_onnx/text/tokenizer/`

输入：
- 一条实时文本字符串

接口：

```python
engine = build_runtime_engine(model_dir="deploy_onnx/text")
result = predict_text(engine, "我今天很难受")
```

输出标签：
- `positive`
- `negative`

## 5. 语音

路径：
- `deploy_onnx/audio/infer_audio.py`
- `deploy_onnx/audio/model.onnx`
- `deploy_onnx/audio/labels.json`
- `deploy_onnx/audio/preprocessor/`

输入：
- 一段音频数组 `np.ndarray`
- 推荐采样率 `16000 Hz`

接口：

```python
engine = build_runtime_engine(model_dir="deploy_onnx/audio")
result = predict_audio(engine, audio_16k)
```

输出标签：
- `angry`
- `happy`
- `neutral`
- `sad`

补充：
- `extra.topk` 会返回 top-k 结果

## 6. 面部

路径：
- `deploy_onnx/face/infer_face.py`
- `deploy_onnx/face/model.onnx`

输入：
- 一帧 BGR 图像 `np.ndarray`

接口：

```python
engine = build_runtime_engine(model_path="deploy_onnx/face/model.onnx")
result = infer_image(engine, frame_bgr)
```

输出标签：
- `angry`
- `disgust`
- `fear`
- `happy`
- `sad`
- `surprised`
- `neutral`

补充：
- 返回值直接是单帧情绪识别结果字典
- 如果当前帧没有检测到人脸，会返回 `status=no_face`
- 返回结果包含：
  - `status`
  - `modality`
  - `dominant_emotion`
  - `dominant_emotion_zh`
  - `confidence`
  - `scores`

## 7. 姿态

路径：
- `deploy_onnx/pose/infer_pose.py`
- `deploy_onnx/pose/model.onnx`
- `deploy_onnx/pose/labels.json`

当前姿态模型使用 `shared21` 关键点体系，标签为：
- `ang`
- `sad`
- `neu`
- `hap`

### 7.1 shared21 关键点

共 21 个关键点：
- `pelvis`
- `spine`
- `spine_upper`
- `neck`
- `head`
- `left_shoulder`
- `left_elbow`
- `left_wrist`
- `right_shoulder`
- `right_elbow`
- `right_wrist`
- `left_hip`
- `left_knee`
- `left_ankle`
- `right_hip`
- `right_knee`
- `right_ankle`
- `left_thumb`
- `left_index`
- `right_thumb`
- `right_index`

### 7.2 支持两种输入方式

方式 A：直接传 `shared21` 序列
- 推荐形状：`[T, 21, 4]`
- 字段顺序：`x / y / z / visibility`

方式 B：直接传 `MediaPipe Pose` 的 33 点序列
- 形状：`[T, 33, 4]`
- 接口内部会自动做 `MediaPipe 33 -> shared21` 关节映射

### 7.3 序列接口

```python
engine = build_runtime_engine(model_path="deploy_onnx/pose/model.onnx")
result = predict_sequence(engine, pose_sequence)
```

### 7.4 实时视频接口

```python
engine = build_runtime_engine(model_path="deploy_onnx/pose/model.onnx")
vis_frame, result = predict_frame(engine, frame_bgr)
close_runtime_engine(engine)
```

补充：
- `predict_frame(...)` 内部会先跑 `MediaPipe Pose`
- 结果里的 `extra.confidences` 是四类完整分数
- 如果关键点帧数还不够，`label` 会先返回 `collecting`

## 8. 联调说明

`deploy_onnx/test_multimodal_demo.py` 会同时调用文本、语音、面部、姿态四个 ONNX 接口。

它适合做联调验证，但依赖：
- 摄像头
- 麦克风
- 本机 OpenCV 窗口显示

所以它更像“联调入口”，不是团队业务系统的正式接入方式。

### 8.1 测试命令

使用同一个脚本，通过 `--modality` 指定测试某一模态或四模态联调：

文本：

```powershell
python deploy_onnx\test_multimodal_demo.py --modality text
```

语音：

```powershell
python deploy_onnx\test_multimodal_demo.py --modality audio
```

面部：

```powershell
python deploy_onnx\test_multimodal_demo.py --modality face --camera-id 0
```

姿态：

```powershell
python deploy_onnx\test_multimodal_demo.py --modality pose --camera-id 0
```

四模态联调：

```powershell
python deploy_onnx\test_multimodal_demo.py --modality all --camera-id 0
```

补充参数：

```powershell
--camera-width 640 --camera-height 360
--audio-window-seconds 2.0
--audio-hop-seconds 0.5
--audio-min-rms 0.003
--pose-window 96
```

退出方式：
- `text`：终端输入 `exit`
- `audio`：`Ctrl + C`
- `face` / `pose` / `all`：窗口按 `q`
