# 刘倩 `face（表情识别模块）` 接口规范与标准标签输出规范 V1

更新时间：2026-04-07

## 1. 文档目的

本文档只定义刘倩负责的 `face（表情识别模块）` 交付要求：

1. 单帧表情识别接口怎么收输入
2. 单帧表情识别接口怎么返回 `JSON（数据格式）`
3. 标准英文标签和中文标签必须怎么统一
4. 哪些内容不属于刘倩模块职责

## 2. 职责边界

刘倩模块只负责：

1. 输入一帧图像
2. 检测人脸并选择主脸
3. 输出这一帧的主情绪结果
4. 输出主情绪置信度
5. 输出七分类概率分布
6. 输出 `no_face（无人脸）` 状态

刘倩模块不负责：

1. 累计 `detections（检测序列）`
2. 生成 `summary（摘要）`
3. 量表评估提交逻辑
4. 风险评估逻辑
5. 前端定时采样逻辑
6. 人脸框绘制与页面叠框展示

说明：

1. `累计检测序列 -> 生成摘要` 由主系统集成层负责
2. `box（人脸框）` 不是本次新模块替换的必做字段

## 3. 标准标签输出规范

### 3.1 标准英文标签

刘倩模块对外输出时，`dominant_emotion（主情绪标签）` 以及 `scores（概率分布）` 的键，必须严格使用以下 7 个标准标签：

```json
["angry", "disgust", "fear", "happy", "sad", "surprised", "neutral"]
```

### 3.2 标准中文标签

英文标签和中文展示名统一对应如下：

| 英文标签 | 中文标签 |
| --- | --- |
| `angry` | 愤怒 |
| `disgust` | 厌恶 |
| `fear` | 害怕 |
| `happy` | 高兴 |
| `sad` | 悲伤 |
| `surprised` | 惊讶 |
| `neutral` | 中性 |

### 3.3 标签归一规则

如果模型原始输出不是标准标签，必须先归一后再对外返回。

统一规则：

1. `surprise -> surprised`
2. `fearful -> fear`
3. `disgusted -> disgust`

要求：

1. 对外返回只允许出现标准标签
2. 不允许把 `surprise` 直接作为最终接口输出

## 4. 推荐接口

推荐接口：

`POST /api/v1/emotion-recognition/frame-infer`

如果第一阶段还没有封装成 `HTTP（网络接口）`，那么 `Python（编程语言）` 函数返回对象也必须与第 `6` 节的 `data.result` 结构保持一致。

## 5. 请求规范

### 5.1 请求体

```json
{
  "image_base64": "......",
  "image_format": "jpeg",
  "session_id": "sds-flow-92d95142",
  "frame_id": "frame-000123",
  "timestamp": "2026-04-07T15:20:30+08:00"
}
```

### 5.2 请求字段说明

| 字段 | 是否必填 | 类型 | 说明 |
| --- | --- | --- | --- |
| `image_base64` | 是 | `string（字符串）` | 单帧图像内容，`Base64（编码文本）` |
| `image_format` | 是 | `string（字符串）` | 如 `jpeg / png` |
| `session_id` | 否 | `string（字符串）` | 会话标识，便于联调排查 |
| `frame_id` | 否 | `string（字符串）` | 帧标识，便于联调排查 |
| `timestamp` | 否 | `string（字符串）` | 采样时间，建议 `ISO 8601（国际时间格式）` |

## 6. 返回规范

### 6.1 成功返回

```json
{
  "code": 0,
  "message": "ok",
  "data": {
    "result": {
      "status": "ok",
      "modality": "face",
      "dominant_emotion": "sad",
      "dominant_emotion_zh": "悲伤",
      "confidence": 0.83,
      "scores": {
        "angry": 0.02,
        "disgust": 0.01,
        "fear": 0.04,
        "happy": 0.03,
        "sad": 0.83,
        "surprised": 0.01,
        "neutral": 0.06
      }
    }
  },
  "request_id": "req-face-20260407-0001",
  "timestamp": "2026-04-07T15:20:30+08:00"
}
```

### 6.2 无人脸返回

无人脸不是错误，而是成功业务结果。

```json
{
  "code": 0,
  "message": "ok",
  "data": {
    "result": {
      "status": "no_face",
      "modality": "face",
      "dominant_emotion": "neutral",
      "dominant_emotion_zh": "中性",
      "confidence": 0.0,
      "scores": {}
    }
  },
  "request_id": "req-face-20260407-0002",
  "timestamp": "2026-04-07T15:20:31+08:00"
}
```

### 6.3 错误返回

只有模型推理失败、输入不合法、服务内部异常时，才走错误返回。

```json
{
  "code": 5001,
  "message": "model_inference_failed",
  "data": null,
  "request_id": "req-face-20260407-0003",
  "timestamp": "2026-04-07T15:20:32+08:00"
}
```

## 7. 返回字段硬约束

### 7.1 `data.result` 必填字段

| 字段 | 是否必填 | 类型 | 说明 |
| --- | --- | --- | --- |
| `status` | 是 | `string（字符串）` | 只允许 `ok / no_face / error` |
| `modality` | 是 | `string（字符串）` | 固定为 `face` |
| `dominant_emotion` | 是 | `string（字符串）` | 必须使用标准英文标签 |
| `dominant_emotion_zh` | 是 | `string（字符串）` | 必须使用标准中文标签 |
| `confidence` | 是 | `number（数值）` | 范围 `0~1` |
| `scores` | 是 | `object（对象）` | 七分类概率分布；无人脸时允许为空对象 |

### 7.2 可选调试字段

如联调阶段有需要，可以额外返回以下字段，但主系统不强依赖：

1. `latency_ms（推理耗时）`
2. `raw_emotion（模型原始标签）`
3. `faces_detected（检测到的人脸数）`

### 7.3 不要求返回的字段

以下字段不是本次交付必做项：

1. `box（人脸框）`
2. 每张脸的明细数组
3. `annotated_image（标注图像）`
4. 会话级 `detections（检测序列）`
5. 会话级 `summary（摘要）`

## 8. `scores（概率分布）` 规范

要求：

1. `scores` 的键必须严格覆盖这 7 个标准标签，不能多也不能少
2. `scores` 的值必须是 `0~1` 的概率
3. `dominant_emotion` 必须与 `scores` 中最大值对应
4. 正常识别时建议 `scores` 概率和接近 `1`

标准示例：

```json
{
  "angry": 0.02,
  "disgust": 0.01,
  "fear": 0.04,
  "happy": 0.03,
  "sad": 0.83,
  "surprised": 0.01,
  "neutral": 0.06
}
```

## 9. 实现完成后的自检清单

刘倩交付前请自检：

1. 能接收单帧图像并稳定返回结果
2. 最终输出标签只使用标准 7 标签
3. `surprise` 已统一映射成 `surprised`
4. 无人脸时返回 `code=0`、`status=no_face`
5. 成功返回体结构与本文档一致
6. 不依赖主系统前端才能单独测试

## 10. 一句话交付结论

刘倩模块本次只需要交付一个“单帧表情识别接口”，对外稳定返回：

`status + dominant_emotion + dominant_emotion_zh + confidence + scores`

不需要交付：

`box + detections + summary`
