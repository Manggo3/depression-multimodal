# 人脸模态（Face）

## 1. 目标
- 在同一批人脸图像上对比情绪识别模型。
- 输出速度、可用性和可选精度指标，支撑多模态融合。

## 2. 核心脚本
- 推理脚本（实时+本地）：`face/face.py`
- 对比评测：`face/benchmark_face_model.py`

## 3. 环境配置
```bash
conda create -n face_env python=3.9 -y
conda activate face_env
pip install opencv-python numpy onnxruntime

# 可选（用于对比）
pip install deepface==0.0.99 retina-face==0.0.17 tensorflow==2.10.1
pip install fer
```

## 4. 模型大小、分类类别与类别数
说明：ONNX 体积为本地文件实测；DeepFace/FER 为常见下载体积范围。

| 模型 | 后端 | 体积（约） | 官方/常见分类类别 | 类别数 |
|---|---|---:|---|---:|
| `onnx_fer_resnet18` | ONNX | `42.61 MB` | `angry, disgust, fear, happy, sad, surprise, neutral` | 7 |
| `onnx_kdef_resnet18_color` | ONNX | `42.64 MB` | `angry, disgust, fear, happy, sad, surprise, neutral` | 7 |
| `deepface_emotion` | DeepFace | `80MB ~ 120MB` | 常见同 7 类（以运行时返回为准） | 常见 7 |
| `fer_default` | FER | `20MB ~ 40MB` | 常见同 7 类（以运行时返回为准） | 常见 7 |

## 5. 最终选择（Face）
最终模型：`onnx_fer_resnet18`

## 6. 运行脚本（face.py）

```bash
# 实时摄像头
python face/face.py --camera-id 0 --camera-backend auto
```

```bash
# 本地图像
python face/face.py --input-path "D:\\path\\to\\face.jpg" --show
```

```bash
# 本地视频
python face/face.py --input-path "D:\\path\\to\\face_video.mp4" --show
```

```bash
# 可选：保存可视化结果
python face/face.py --input-path "D:\\path\\to\\face.jpg" --save-path "face/output/face_result.jpg"
python face/face.py --input-path "D:\\path\\to\\face_video.mp4" --save-path "face/output/face_result.mp4"
```

## 7. Benchmark 运行脚本

```bash
python face/benchmark_face_model.py --image-dir face/samples --out-dir face/output
```

```bash
python face/benchmark_face_model.py --image-dir face/samples --manifest-path face/samples/labels.csv --out-dir face/output
```

`labels.csv` 需包含：`image_path,label`

## 8. 输出文件
- `face/output/face_benchmark_summary.csv`
- `face/output/face_benchmark_details.json`
