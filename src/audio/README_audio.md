# Audio 模块说明

## 1. 目标
- 在同一批音频上比较语音情绪识别模型效果与速度。

## 2. 关键脚本
- 推理：`src/audio/audio.py`
- 基准测试：`src/audio/benchmark_audio_model.py`

## 3. 常用命令

实时/文件推理：
```bash
python -u src/audio/audio.py --list-devices
python -u src/audio/audio.py
python -u src/audio/audio.py --audio-file "D:\path\to\your.wav"
```

基准测试：
```bash
python src/audio/benchmark_audio_model.py --audio-csv datasets/iemocap/manifests/audio_session5.csv --out-dir experiments/audio/benchmark
```

## 4. 输出位置
- `experiments/audio/benchmark/ser_benchmark_summary.csv`
- `experiments/audio/benchmark/ser_benchmark_details.json`
