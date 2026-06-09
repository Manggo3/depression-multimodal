# Face 模块说明

## 目标

面部表情识别，为多模态系统提供面部模态情绪识别能力。

## 关键脚本

| 脚本 | 说明 |
|---|---|
| `face.py` | 单帧推理（摄像头/图片） |
| `benchmark_face_model.py` | 多模型基准测试 |

## 候选模型

| 模型 | 后端 | 大小 | 说明 |
|---|---|---|---|
| `onnx_fer_resnet18` | ONNX Runtime | 45 MB | **暂定主推荐**，部署友好 |
| `onnx_kdef_resnet18_color` | ONNX Runtime | 45 MB | KDEF 彩色版 |
| `hsemotion_b0` | PyTorch | 16 MB | EfficientNet-B0，FER2013 ACC_4=0.73 |
| `hsemotion_b2` | PyTorch | 30 MB | EfficientNet-B2 |
| `deepface_emotion` | DeepFace | 100+ MB | 框架封装 |
| `fer_default` | FER | 100+ MB | 框架封装 |

## 常用命令

```bash
conda activate face310

# 摄像头推理
python src/face/face.py --camera-id 0 --camera-backend auto

# 图片推理
python src/face/face.py --input-path "path/to/face.jpg" --show

# 基准测试
python src/face/benchmark_face_model.py \
  --manifest-csv datasets/emotiontalk/manifests/face_emotiontalk_4class_test_1f.csv \
  --out-dir experiments/face/emotiontalk_1f
```

## 标签方案

- **7 类主表**（面部本命）：angry / disgust / fear / happy / sad / surprised / neutral
- **4 类跨模态**：angry / happy / neutral / sad

## 当前结果

### EmotionTalk 对话视频（1帧/utt, 1,560 四类样本）

| 模型 | ACC_4 | F1_4 | no_face | FPS |
|---|---|---|---|---|
| **onnx_fer_resnet18** | **0.5162** | 0.3733 | **0%** | **22.9** |
| hsemotion_b0 | 0.4234 | **0.3797** | 0% | 12.0 |
| hsemotion_b2 | 0.4179 | 0.3748 | 0% | 9.3 |
| onnx_kdef_resnet18_color | 0.1364 | 0.1446 | 0% | 23.1 |

### FER2013 标准基准（7,178 张）

| 模型 | ACC_7 | F1_7 | ACC_4 | F1_4 |
|---|---|---|---|---|
| hsemotion_b0 | **0.5026** | **0.3698** | **0.7268** | **0.6920** |

### 关键发现

1. **不是模型的问题，是数据的问题**：同一个 HSEmotion B0 在 FER2013 上 ACC_4=0.73，在 EmotionTalk 上 ACC_4=0.42，差距 31pp
2. EmotionTalk 对话视频中面部表情天然模糊（侧脸、遮挡、neutral 占 60%）
3. DNN 检测器将 no_face 从 26% 降至 0%

## 输出位置

- `experiments/face/{experiment}/`
  - `face_benchmark_summary.csv`
  - `face_benchmark_final.csv`
  - 对比图表 `.png`
