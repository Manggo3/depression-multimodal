# Face 模块说明

## 1. 目标
- 人脸情绪识别推理与基准测试。

## 2. 关键脚本
- 推理：`src/face/face.py`
- 基准测试：`src/face/benchmark_face_model.py`

## 3. 常用命令
```bash
python src/face/face.py --camera-id 0 --camera-backend auto
python src/face/face.py --input-path "D:\path\to\face.jpg" --show
python src/face/benchmark_face_model.py --out-dir experiments/face
```
