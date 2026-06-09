# 姿态产物索引

## 方案文档

- 姿态总方案：`D:\LQ\pythonProject\抑郁症项目\docs\姿态情绪识别模型测试对比解决方案.md` [OK]
- 阶段二接入清单：`D:\LQ\pythonProject\抑郁症项目\docs\姿态阶段二接入清单.md` [OK]
- 阶段三迁移准备清单：`D:\LQ\pythonProject\抑郁症项目\docs\姿态阶段三迁移准备清单.md` [OK]

## 阶段性状态

- 姿态总目标状态：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\goal_status\pose_goal_status.md` [OK]
- 姿态主线验证状态：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\verification\pose_pipeline_verification.md` [OK]
- 阶段三状态：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\stage3_status\stage3_status.md` [OK]
- 外部迁移就绪检查：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\stage3_status\external_transfer_readiness.md` [OK]

## 核心结果表

- 阶段一基线汇总：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\pose_baseline_summary.csv` [OK]
- 当前 backbone 主表：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\pose_backbone_comparison_current.csv` [OK]
- Session5 repeated-seed 均值方差：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\session5_repeated_seed_pilot\session5_repeated_seed_mean_std.csv` [OK]
- body-part repeated-seed 均值方差：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\bodypart_ablation_repeated_seed\session5_bodypart_repeated_seed_mean_std.csv` [OK]
- warm-start dry-run 对照：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\warmstart_dryrun_comparison.csv` [OK]

## 统一汇报

- 统一汇报摘要：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\pose_selection_summary.md` [OK]
- 统一汇总表：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\pose_selection_summary.csv` [OK]
- 统一汇报 docx：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\姿态情绪识别模型阶段性比较与主线建议.docx` [OK]

## 关键图表

- Kinematic backbone 对比：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\pose_kinematic_scores.png` [OK]
- Session5 backbone 对比：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\pose_session5_scores.png` [OK]
- Session5 稳定性：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\pose_session5_stability.png` [OK]
- Session5 per-seed 趋势：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\pose_session5_per_seed.png` [OK]
- Session5 body-part：`D:\LQ\pythonProject\抑郁症项目\reports\pose_selection_unified\pose_session5_bodypart_ablation.png` [OK]
- warm-start delta：`D:\LQ\pythonProject\抑郁症项目\experiments\pose\stage3_status\warmstart_dryrun_deltas.png` [OK]

## 关键脚本

- AGCN 训练：`D:\LQ\pythonProject\抑郁症项目\src\pose\models\train_agcn.py` [OK]
- CTR-GCN 训练：`D:\LQ\pythonProject\抑郁症项目\src\pose\models\train_ctrgcn.py` [OK]
- warm-start 实验：`D:\LQ\pythonProject\抑郁症项目\scripts\run_pose_warmstart_experiment.py` [OK]
- 外部迁移总控：`D:\LQ\pythonProject\抑郁症项目\scripts\run_pose_external_transfer_pipeline.py` [OK]
- 主线验证：`D:\LQ\pythonProject\抑郁症项目\scripts\verify_pose_pipeline_status.py` [OK]
