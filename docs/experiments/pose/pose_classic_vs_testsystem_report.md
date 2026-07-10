# Pose 传统特征模型结果

- 模型: `random_forest`
- 任务: `上半身三分类情绪` (`three_class`)
- 特征数: `273`
- 训练样本: `12123`
- 验证样本: `1467`
- 测试样本: `1429`

## Validation

- ACC: `0.5290`
- Macro-F1: `0.3033`
- UAR: `0.3613`

## Test

- ACC: `0.5710`
- Macro-F1: `0.3350`
- UAR: `0.3598`

## Top Features

- `vertical_motion_median`: `0.006937`
- `vertical_motion_mean`: `0.006485`
- `right_arm_angle_max`: `0.006451`
- `lateral_motion_p10`: `0.006426`
- `vertical_motion_p10`: `0.006400`
- `visibility_mean_min`: `0.006170`
- `visibility_mean_p10`: `0.006087`
- `lateral_motion_median`: `0.005994`
- `shoulder_angle_median`: `0.005855`
- `visibility_mean_mean`: `0.005843`
