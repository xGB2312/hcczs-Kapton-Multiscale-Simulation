# Lambda Threshold Replicates

Purpose: test repeatability near the medium-UV lambda threshold.

| Case | lambda | impact x offset (mm) | impact y offset (mm) | failure strain |
|---|---:|---:|---:|---:|
| `lambda_0p0_rep1` | 0.0 | 0.000 | 0.000 | 0.0589 |
| `lambda_0p0_rep2` | 0.0 | 0.035 | 0.000 | 0.0589 |
| `lambda_0p0_rep3` | 0.0 | 0.000 | 0.035 | 0.0589 |
| `lambda_4p0_rep1` | 4.0 | 0.000 | 0.000 | 0.0578 |
| `lambda_4p0_rep2` | 4.0 | 0.035 | 0.000 | 0.0578 |
| `lambda_4p0_rep3` | 4.0 | 0.000 | 0.035 | 0.0578 |
| `lambda_5p0_rep1` | 5.0 | 0.000 | 0.000 | 0.0575 |
| `lambda_5p0_rep2` | 5.0 | 0.035 | 0.000 | 0.0575 |
| `lambda_5p0_rep3` | 5.0 | 0.000 | 0.035 | 0.0575 |
| `lambda_6p0_rep1` | 6.0 | 0.000 | 0.000 | 0.0572 |
| `lambda_6p0_rep2` | 6.0 | 0.035 | 0.000 | 0.0572 |
| `lambda_6p0_rep3` | 6.0 | 0.000 | 0.035 | 0.0572 |
| `lambda_7p0_rep1` | 7.0 | 0.000 | 0.000 | 0.0570 |
| `lambda_7p0_rep2` | 7.0 | 0.035 | 0.000 | 0.0570 |
| `lambda_7p0_rep3` | 7.0 | 0.000 | 0.035 | 0.0570 |

Run in Windows PowerShell:

```powershell
cd C:\Users\92702\Documents\Codex\2026-05-12\new-chat\lsdyna_sci_lambda_threshold_replicates
powershell -ExecutionPolicy Bypass -File .\run_threshold_replicates_windows.ps1
```

Summarize:

```powershell
cd C:\Users\92702\Documents\Codex\2026-05-12\new-chat
& 'C:\Users\92702\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' summarize_sci_threshold_replicates.py
cat .\lsdyna_sci_lambda_threshold_replicates\threshold_replicates_summary.md
```
