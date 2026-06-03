# Suggested LS-PrePost Screenshot Cases

Open the following folders in LS-PrePost and prioritize `d3plot`, `d3plot01`, and `d3plot02` for cloud plots and failure evolution snapshots.

| Case | Suggested use in paper | Why this case | Folder |
|---|---|---|---|
| `lambda_0p0_rep1` | Baseline intact cloud / no-failure reference | Center impact, no failed solids, best clean control panel. | `lsdyna_sci_lambda_threshold_replicates\lambda_0p0_rep1` |
| `lambda_4p0_rep2` | First threshold failure evidence | Smallest lambda with observed failure; good onset-of-coupling illustration. | `lsdyna_sci_lambda_threshold_replicates\lambda_4p0_rep2` |
| `lambda_5p0_rep2` | Mid-threshold representative case | Same failure count as lambda 4 but with earlier failure time. | `lsdyna_sci_lambda_threshold_replicates\lambda_5p0_rep2` |
| `lambda_6p0_rep2` | Pre-critical strengthening of failure trend | Failure occurs earlier again; useful for monotonic timing trend. | `lsdyna_sci_lambda_threshold_replicates\lambda_6p0_rep2` |
| `lambda_7p0_rep1` | Strong-coupling final figure | Highest failed-solid count and the only deleted-node event; strongest visual evidence. | `lsdyna_sci_lambda_threshold_replicates\lambda_7p0_rep1` |

## Recommended Figure Sequence

1. `lambda_0p0_rep1`: intact baseline panel.
2. `lambda_4p0_rep2`: first onset failure panel.
3. `lambda_7p0_rep1`: strongest failure / collapse panel.

If you need a five-panel appendix or supplementary figure, add `lambda_5p0_rep2` and `lambda_6p0_rep2` between the onset and strongest-failure panels.
