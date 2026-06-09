# 姿态目标总状态

- 目标状态：`active`

## 阶段 1

- 状态：`completed`
- 证据：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\pose_baseline_summary.csv`
- `Kinematic` 当前最佳单模型：`ST-GCN`，ACC `0.5760` / F1 `0.5768` / UAR `0.5964`
- `Session5` 现有最佳单模型基线：`ST-GCN`，ACC `0.2768` / F1 `0.2499` / UAR `0.3840`

## 阶段 2

- 状态：`completed`
- `Session5 repeated-seed`
  - `AGCN`：ACC `0.4518 ± 0.0997` / F1 `0.3737 ± 0.0764` / UAR `0.4701 ± 0.0483`
  - `CTR-GCN`：ACC `0.4554 ± 0.1350` / F1 `0.3559 ± 0.1172` / UAR `0.4579 ± 0.1371`
  - 当前推荐：`AGCN`
- `body-part`
  - `torso_arms`：ACC `0.3308` / UAR `0.3752`
  - `upper_body_no_hands`：ACC `0.3361` / UAR `0.3700`

## 阶段 3

- 状态：`technical_validation_completed`
- 真实 `BEAT` 完成：`False`
- `BEAT` readiness：`missing`
- `iMiGUE` readiness：`missing`
- 当前结论：阶段三技术验证已完成，正式迁移实验仍缺真实外部原始数据。

## 验证

- 状态：`completed`
- 证据：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\verification\pose_pipeline_verification.json`
- 当前验证覆盖：
  - 关键产物存在性
  - repeated-seed backbone 一致性
  - body-part 子集完整性
  - unified summary 是否纳入 `Pseudo-BEAT warm-start dry-run`

## 产物索引

- 状态：`completed`
- 证据：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\artifact_index\pose_artifact_index.md`
- 作用：统一查看 docs / experiments / reports / scripts 中的关键姿态产物

## 一键维护

- 入口：`D:\LQ\pythonProject\抑郁症项目\scripts\rebuild_pose_bundle.py`
- 作用：统一重建阶段三状态、外部数据检查、总状态、产物索引、统一汇报和主线验证
- 最近一次运行状态：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\bundle_status\rebuild_pose_bundle_status.md`

## 总体建议

- 研究主线：`AGCN`
- 工程连续性基线：`ST-GCN`
- 外部迁移优先级：`BEAT->AGCN`，然后 `BEAT->CTR-GCN`

## 尚未完成

- 真实 `BEAT` shared21 转换
- 真实 `AGCN scratch vs warm-start`
- 真实 `CTR-GCN scratch vs warm-start`
