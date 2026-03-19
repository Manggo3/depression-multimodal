# 语音模态（Audio）

## 1. 目标
- 在同一批音频上对比语音情绪识别模型（SER）的效果与速度。
- 输出模型级汇总和样本级明细，便于实验分析与多模态融合。
- 提供可直接落地的实时语音情感识别脚本（`audio.py`）。

## 2. 核心脚本
- 对比评测：`audio/benchmark_audio_model.py`
- 推理脚本（实时+本地）：`audio/audio.py`

## 3. 环境配置
推荐环境：`audio_env`（Python 3.9）

```bash
conda create -n audio_env python=3.9 -y
conda activate audio_env
pip install torch torchaudio transformers soundfile librosa funasr numpy sounddevice
```

## 4. Benchmark 测试数据来源
`benchmark_audio_model.py` 默认从 `data/output/audio_session5.csv` 读取测试音频。

- 默认参数：`--audio-csv data/output/audio_session5.csv`
- 默认最多测试前 `300` 条（`--max-csv-files 300`）
- CSV 需包含列之一：`wav_path` / `audio_path` / `path`

## 5. 模型大小、分类类别与类别数
说明：不同镜像源/版本会有少量浮动；类别以模型官方 `id2label`/输出为准。

| 模型 | 后端 | 体积（约） | 官方分类类别（常见） | 类别数 |
|---|---|---:|---|---:|
| `iic/emotion2vec_plus_base` | FunASR | `1.0GB ~ 1.2GB` | `angry, disgusted, fearful, happy, neutral, sad, surprised, other, unknown` | 9 |
| `iic/emotion2vec_plus_large` | FunASR | `1.9GB ~ 2.0GB` | `angry, disgusted, fearful, happy, neutral, sad, surprised, other, unknown` | 9 |
| `iic/SenseVoiceSmall` | FunASR | `0.9GB ~ 1.0GB` | 常见输出 `angry, happy, sad, neutral`（以实际输出为准） | 常见 4 |
| `superb/wav2vec2-base-superb-er` | Transformers | `0.35GB ~ 0.40GB` | `ang, hap, neu, sad` | 4 |

## 6. 最终选择（Audio）
最终模型：`superb/wav2vec2-base-superb-er`

## 7. 运行脚本（audio.py）

```bash
# 查看麦克风设备
python -u audio/audio.py --list-devices
```

```bash
# 实时麦克风
python -u audio/audio.py
```

```bash
# 本地单音频文件
python -u audio/audio.py --audio-file "D:\\path\\to\\your.wav"
```

```bash
# 可选：输出官方标签（默认）或可读标签
python -u audio/audio.py --audio-file "D:\\path\\to\\your.wav" --label-format official
python -u audio/audio.py --audio-file "D:\\path\\to\\your.wav" --label-format readable
```

## 8. Benchmark 运行脚本

```bash
python audio/benchmark_audio_model.py
```

```bash
python audio/benchmark_audio_model.py --audio-csv data/output/audio_session5.csv --max-csv-files 300 --models-json "[{\"name\":\"superb_wav2vec2_er\",\"backend\":\"transformers\",\"model_id\":\"superb/wav2vec2-base-superb-er\"}]"
```

## 9. 输出文件
- `audio/output/ser_benchmark_summary.csv`
- `audio/output/ser_benchmark_details.json`
