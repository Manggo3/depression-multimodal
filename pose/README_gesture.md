# 姿态模态（Pose/Gesture）

## 1. 目标
- 在同一批视频帧上对比姿态关键点检测模型。
- 输出速度与关键点稳定性指标，支持后续手势/行为识别。

## 2. 核心脚本
- 推理脚本（实时+本地）：`pose/pose.py`
- 对比评测：`pose/benchmark_pose_model.py`

## 3. 环境配置
推荐环境：`pose_env`（Python 3.9）

```bash
conda create -n pose_env python=3.9 -y
conda activate pose_env
pip install mediapipe==0.10.14 numpy==1.26.4 protobuf==4.25.3 opencv-python==4.9.0.80

# 若启用 MMPose 对比
pip install mmpose mmengine mmcv-lite
```

## 4. 模型大小、类别体系与类别数
说明：Pose 任务不是情绪分类任务，这里的“类别”指关键点集合而非情绪标签。

| 模型/后端 | 体积（约） | 关键点类别体系 | 类别数（关键点数） |
|---|---:|---|---:|
| `mediapipe_pose` | `8MB ~ 20MB` | BlazePose 关键点（全身） | 33 |
| `mmpose`（`rtmpose-m` + `rtmdet_m`） | `150MB ~ 300MB` | COCO 2D 关键点 | 17 |

## 5. 最终选择（Pose）
最终模型：`MediaPipe Pose`

## 6. 运行脚本（pose.py）

```bash
# 实时摄像头
python pose/pose.py --camera-id 0 --camera-backend auto --show
```

```bash
# 本地图像
python pose/pose.py --input-path "D:\\path\\to\\pose.jpg" --show
```

```bash
# 本地视频
python pose/pose.py --input-path "D:\\path\\to\\pose_video.mp4" --show
```

```bash
# 可选：保存可视化结果
python pose/pose.py --input-path "D:\\path\\to\\pose.jpg" --save-path "pose/output/pose_result.jpg"
python pose/pose.py --input-path "D:\\path\\to\\pose_video.mp4" --save-path "pose/output/pose_result.mp4"
```

## 7. Benchmark 运行脚本

```bash
python pose/benchmark_pose_model.py --camera-id 0 --camera-backend dshow --max-frames 120 --out-dir pose/output
```

```bash
python pose/benchmark_pose_model.py --video-path your_video.mp4 --max-frames 120 --out-dir pose/output
```

## 8. 输出文件
- `pose/output/pose_benchmark_summary.csv`
- `pose/output/pose_benchmark_details.json`

核心指标：
- `avg_fps`
- `avg_infer_seconds_per_frame`
- `missing_keypoint_ratio`
- `status/error`
