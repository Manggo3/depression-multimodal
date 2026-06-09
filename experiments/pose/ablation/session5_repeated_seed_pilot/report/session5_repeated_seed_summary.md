# Session5 Pose Repeated-Seed Summary

## Inputs

- Per-seed summary: `D:\LQ\pythonProject\抑郁症项目\experiments\pose\session5_repeated_seed_pilot\session5_repeated_seed_summary_all.csv`
- Mean/std summary: `D:\LQ\pythonProject\抑郁症项目\experiments\pose\session5_repeated_seed_pilot\session5_repeated_seed_mean_std.csv`

## Current 5-seed result

- `AGCN`: `ACC 0.4518 ± 0.0997` / `F1 0.3737 ± 0.0764` / `UAR 0.4701 ± 0.0483`
- `CTR-GCN`: `ACC 0.4554 ± 0.1350` / `F1 0.3559 ± 0.1172` / `UAR 0.4579 ± 0.1371`

## Interpretation

- `CTR-GCN` has a slightly higher mean `ACC`, but the variance is still clearly larger.
- `AGCN` has better mean `F1` and mean `UAR`, and both metrics are more stable across seeds.
- On the current `Session5` repeated-seed evidence, `AGCN` is the safer stage-two recommendation if the selection criterion prioritizes average performance and stability instead of best single-run score.

## Per-seed table

| Model | Seed | ACC | F1 | UAR |
|---|---:|---:|---:|---:|
| `AGCN` | 42 | 0.3214 | 0.2641 | 0.4231 |
| `AGCN` | 52 | 0.4018 | 0.3506 | 0.4736 |
| `AGCN` | 62 | 0.5179 | 0.4457 | 0.5336 |
| `AGCN` | 72 | 0.6071 | 0.4735 | 0.5112 |
| `AGCN` | 82 | 0.4107 | 0.3347 | 0.4090 |
| `CTR-GCN` | 42 | 0.1964 | 0.1725 | 0.2983 |
| `CTR-GCN` | 52 | 0.5670 | 0.4772 | 0.5603 |
| `CTR-GCN` | 62 | 0.5357 | 0.2700 | 0.2969 |
| `CTR-GCN` | 72 | 0.5268 | 0.4619 | 0.6312 |
| `CTR-GCN` | 82 | 0.4509 | 0.3980 | 0.5028 |
