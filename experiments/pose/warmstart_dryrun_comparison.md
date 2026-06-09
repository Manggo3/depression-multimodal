# Warm-Start Dry-Run Comparison

This is a technical validation only, not a formal BEAT transfer result.

## AGCN
- scratch: ACC 0.0 / F1 0.0 / UAR 0.0
- warm-start: ACC 0.0 / F1 0.0 / UAR 0.0
- warm minus scratch: ACC 0.000000 / F1 0.000000 / UAR 0.000000

## CTR-GCN
- scratch: ACC 0.125 / F1 0.060000000000000005 / UAR 0.0625
- warm-start: ACC 0.4583333333333333 / F1 0.2391304347826087 / UAR 0.22916666666666666
- warm minus scratch: ACC 0.333333 / F1 0.179130 / UAR 0.166667

## Interpretation
- AGCN: dry-run did not show a gain under the tiny pseudo-source setup.
- CTR-GCN: dry-run showed a positive warm-start delta on the quick validation subset.
- These results are only useful as pipeline validation and backbone-level transfer sensitivity hints.
- Real conclusions still require the real BEAT Chinese subset.