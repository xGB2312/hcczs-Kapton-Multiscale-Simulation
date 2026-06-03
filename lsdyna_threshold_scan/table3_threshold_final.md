# Table 3 Candidate Summary

This file condenses the LS-DYNA lambda-threshold replicate results into a paper-ready summary.

## Aggregated by Lambda

| lambda | n | failed reps | failure fraction | failed solids mean | failed solids sd | deleted nodes mean | earliest failure (ms) | interpretation |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.0 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0.000 |  | No failure observed; stable baseline. |
| 4.0 | 3 | 2 | 0.667 | 1.333 | 1.155 | 0.000 | 7.9927e-05 | First onset of offset-impact failure; threshold begins to appear. |
| 5.0 | 3 | 2 | 0.667 | 1.333 | 1.155 | 0.000 | 7.4461e-05 | Threshold region remains active; localized failure persists. |
| 6.0 | 3 | 2 | 0.667 | 1.333 | 1.155 | 0.000 | 7.2731e-05 | Coupling-driven failure is sustained and appears earlier. |
| 7.0 | 3 | 3 | 1.000 | 2.667 | 1.155 | 0.333 | 7.0889e-05 | Strong coupling regime; all replicates fail and topological damage intensifies. |

## Raw Replicate Rows

| case | lambda | rep | failed solids | deleted nodes | first failure time (ms) |
|---|---:|---:|---:|---:|---:|
| lambda_0p0_rep1 | 0.0 | 1 | 0 | 0 |  |
| lambda_0p0_rep2 | 0.0 | 2 | 0 | 0 |  |
| lambda_0p0_rep3 | 0.0 | 3 | 0 | 0 |  |
| lambda_4p0_rep1 | 4.0 | 1 | 0 | 0 |  |
| lambda_4p0_rep2 | 4.0 | 2 | 2 | 0 | 7.9927e-05 |
| lambda_4p0_rep3 | 4.0 | 3 | 2 | 0 | 7.993e-05 |
| lambda_5p0_rep1 | 5.0 | 1 | 0 | 0 |  |
| lambda_5p0_rep2 | 5.0 | 2 | 2 | 0 | 7.4461e-05 |
| lambda_5p0_rep3 | 5.0 | 3 | 2 | 0 | 7.4464e-05 |
| lambda_6p0_rep1 | 6.0 | 1 | 0 | 0 |  |
| lambda_6p0_rep2 | 6.0 | 2 | 2 | 0 | 7.2731e-05 |
| lambda_6p0_rep3 | 6.0 | 3 | 2 | 0 | 7.2733e-05 |
| lambda_7p0_rep1 | 7.0 | 1 | 4 | 1 | 8.1939e-05 |
| lambda_7p0_rep2 | 7.0 | 2 | 2 | 0 | 7.0889e-05 |
| lambda_7p0_rep3 | 7.0 | 3 | 2 | 0 | 7.0891e-05 |
