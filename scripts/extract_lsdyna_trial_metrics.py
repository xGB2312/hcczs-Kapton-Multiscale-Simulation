#!/usr/bin/env python3
"""Extract thesis-ready metrics from solved LS-DYNA trial case directories."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lsdyna_mapping.result_extraction import (  # noqa: E402
    collect_case_dirs,
    extract_case_metrics,
    write_case_extraction_tables,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract metrics from solved LS-DYNA trial cases.")
    parser.add_argument(
        "--trial-root",
        default=str(ROOT / "outputs" / "lsdyna_trial_runs" / "all_24_cases"),
        help="Root directory containing solved trial case directories.",
    )
    parser.add_argument(
        "--package-root",
        default=str(ROOT / "outputs" / "lsdyna_cases"),
        help="Root directory containing original exported case packages.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trial_root = Path(args.trial_root)
    package_root = Path(args.package_root)

    rows: list[dict[str, object]] = []
    for trial_case_dir in sorted(collect_case_dirs(trial_root)):
        relative = trial_case_dir.relative_to(trial_root)
        package_case_dir = package_root / relative
        metrics = extract_case_metrics(trial_case_dir, package_case_dir)
        rows.append(metrics.to_row())

    if not rows:
        raise FileNotFoundError(f"No solved case directories found under: {trial_root}")

    metrics_df = pd.DataFrame(rows).sort_values(["lambda_value", "impact_position", "case_id"]).reset_index(drop=True)
    metrics_csv = trial_root / "lsdyna_24_case_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8-sig")

    comparison_rows: list[dict[str, object]] = []
    for (_, _), group_df in metrics_df.groupby(["lambda_value", "impact_position"]):
        from lsdyna_mapping.result_extraction import build_comparison_rows

        comparison_rows.extend(build_comparison_rows(group_df.reset_index(drop=True)))

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_csv = trial_root / "lsdyna_core_comparisons.csv"
    comparison_df.to_csv(comparison_csv, index=False, encoding="utf-8-sig")

    write_case_extraction_tables(metrics_df, package_root=package_root, trial_root=trial_root)

    print(f"Wrote metrics: {metrics_csv}")
    print(f"Wrote comparisons: {comparison_csv}")
    print("Filled post_run_extraction_template.csv and case_run_summary_template.csv in package/trial case directories.")


if __name__ == "__main__":
    main()
