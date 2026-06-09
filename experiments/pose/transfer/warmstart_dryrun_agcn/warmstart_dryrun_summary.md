# AGCN Warm-Start Dry-Run Summary

## Purpose

This dry-run does **not** evaluate the real value of `BEAT` transfer. Its only purpose is to verify that the full stage-3 pipeline is executable:

1. build a `BEAT`-style source dataset
2. convert source BVH files into `shared21`
3. pretrain on the source domain
4. train the target `Session5` model from scratch
5. train the target `Session5` model with `warm-start`
6. summarize `scratch vs warm-start`

## Source Dataset

Pseudo-`BEAT` source domain built from `Kinematic Actors Emotions`:

- actors: `F01`, `F02`, `M01`, `M02`
- labels: `ang`, `sad`, `neu`, `hap`
- total samples: `16`
- generated source manifest:
  - [skeleton_manifest.csv](</D:/LQ/pythonProject/抑郁症项目/experiments/pose/beat_dryrun_shared21/skeleton_manifest.csv>)
- source mapping:
  - [dryrun_mapping.csv](</D:/LQ/pythonProject/抑郁症项目/datasets/beat_dryrun/metadata/dryrun_mapping.csv>)

## Target Dataset

- target manifest:
  - [skeleton_manifest.csv](</D:/LQ/pythonProject/抑郁症项目/experiments/pose/session5_skeleton_shared21/skeleton_manifest.csv>)
- target subset used in this dry-run:
  - train max samples: `64`
  - val max samples: `24`

## Run Setting

- model: `AGCN`
- source epochs: `3`
- target epochs: `3`
- batch size: `8`
- seed: `42`
- source group key: `actor`
- target group key: `dialog`
- device: `RTX 3090`

## Key Technical Result

The warm-start pipeline ran successfully end-to-end.

- source pretrain completed
- target scratch completed
- target warm-start completed
- `AGCN` warm-start loaded `336` compatible backbone parameters and skipped classifier-head parameters

## Current Metrics

See:

- [warmstart_summary.csv](</D:/LQ/pythonProject/抑郁症项目/experiments/pose/warmstart_dryrun_agcn/warmstart_summary.csv>)

Current dry-run summary:

- source pretrain: `ACC 0.25 / F1 0.10 / UAR 0.25`
- target scratch: `ACC 0.00 / F1 0.00 / UAR 0.00`
- target warm-start: `ACC 0.00 / F1 0.00 / UAR 0.00`

## Interpretation

These numbers are **not** meaningful transfer-performance evidence because:

1. the source domain is a tiny pseudo-`BEAT` subset rather than the real `BEAT` dataset
2. source and target epochs are intentionally very short
3. the target split is a tiny quick validation subset

The valid conclusion is only:

- stage-3 code path is now executable
- `init-checkpoint` loading works
- `from scratch vs warm-start` bookkeeping works
- once real `BEAT` data is available, the same scripts can be used directly for the formal experiment
