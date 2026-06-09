# 数据准备

## 数据集总览

| 数据集 | 模态 | 来源 | 规模 | 标签 | 本地路径 |
|---|---|---|---|---|---|
| **EmotionTalk** | text/audio/video | HuggingFace BAAI/Emotiontalk | 19,250 utterances | 7 类情绪 | `datasets/emotiontalk/` |
| **CSEMOTIONS** | audio | HuggingFace AIDC-AI/CSEMOTIONS | 4,160 样本 | 7 类情绪 | `datasets/csemotions/` |
| **IEMOCAP** | audio/video | USC SAIL Lab | Session5: ~300 utterances | 4 类情绪 | `datasets/iemocap/` |
| **Kinematic Actors Emotions** | skeleton (BVH) | PhysioNet | 763 样本 | 4 类情绪 | `datasets/kinematic_actors_emotions/` |
| **FER2013** | face (图片) | Kaggle msambare/fer2013 | 35,887 张 | 7 类表情 | 自动下载 |
| **RAF-DB** | face (图片) | 北邮 PRIS Lab | 15,339 张 | 7 类表情 | 待获取 |

## Manifest 文件

所有数据集通过 manifest CSV 文件统一管理，manifest 位于 `datasets/{dataset}/manifests/`。

### 通用字段

| 字段 | 说明 | 示例 |
|---|---|---|
| `utt_id` | 样本 ID | `G00001_02_01_002` |
| `label_raw` | 原始标签 | `happy` |
| `label_eval` | 评估标签（统一后） | `positive` |
| `split` | 数据划分 | `train` / `val` / `test` |
| `dataset_name` | 数据集标识 | `emotiontalk` |

### 模态特有字段

**text**：
- `text`：文本内容

**audio**：
- `wav_path`：音频文件路径

**face**：
- `image_path`：图片文件路径
- `frame_idx`：帧序号（视频抽帧时）
- `frame_ratio`：帧在视频中的位置比例

**pose**：
- `seq_path`：骨骼序列文件路径（.npz）
- `num_joints`：关节点数
- `subset_name`：骨架子集名称

## Manifest 生成脚本

| 脚本 | 用途 |
|---|---|
| `scripts/data/build_iemocap_manifest.py` | IEMOCAP manifest |
| `scripts/data/build_csemotions_audio_manifest.py` | CSEMOTIONS manifest |
| `scripts/data/build_emotiontalk_audio_manifest.py` | EmotionTalk audio manifest |
| `scripts/data/build_emotiontalk_text_manifest.py` | EmotionTalk text manifest |
| `scripts/data/build_additional_text_manifests.py` | Johnson Dialogue + TIX007 manifest |
| `scripts/data/build_face_frames.py` | EmotionTalk 视频抽帧 + face manifest |
| `scripts/data/kinematic_bvh_to_manifest.py` | BVH → skeleton manifest |
| `scripts/data/build_pose_subset_manifest.py` | 骨架子集 manifest（消融实验用） |

## 标签统一方案

### text：3 类情感极性

| 原始标签 | 极性标签 |
|---|---|
| happy | positive |
| neutral | neutral |
| sad, angry, disgust, fear | negative |
| surprised | 删除（极性不稳定） |

### audio / pose：4 类情绪

保留：`happy` / `neutral` / `sad` / `angry`
删除：`disgust` / `fear` / `surprise` / `playfulness`

### face：7 类 + 4 类双层

7 类（面部本命）：`angry` / `disgust` / `fear` / `happy` / `sad` / `surprised` / `neutral`
4 类（跨模态对齐）：`angry` / `happy` / `neutral` / `sad`

### 标签归一化

不同模型的原始输出标签需要统一归一化：

| 原始输出 | 归一化标签 |
|---|---|
| anger | angry |
| happiness | happy |
| sadness | sad |
| surprise | surprised |
| fearful | fear |
| disgusted | disgust |
| none | neutral |

## EmotionTalk 视频抽帧策略

| 视频时长 | 抽帧数 | 采样位置 |
|---|---|---|
| < 8 秒 | 3 帧 | 20% / 50% / 80% |
| ≥ 8 秒 | 5 帧 | 10% / 30% / 50% / 70% / 90% |

执行脚本：`scripts/data/build_face_frames.py`
