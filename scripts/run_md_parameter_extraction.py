"""Run MD tensile post-processing and degradation-factor extraction."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.io_utils import ensure_dir, load_yaml, save_dataframe
from common.plotting import apply_publication_style, save_figure
from md_tensile.extract_parameters import batch_extract_parameters


def plot_stress_strain(curves: dict[str, pd.DataFrame], labels: dict[str, str], output_base: Path) -> None:
    """Plot the smoothed stress-strain curves for all available MD cases."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    for sample_id, curve in curves.items():
        ax.plot(curve["strain"], curve["stress_smooth"], linewidth=2.0, label=labels.get(sample_id, sample_id))
    ax.set_xlabel("Engineering strain")
    ax.set_ylabel("Stress")
    ax.set_title("MD tensile stress-strain comparison")
    ax.legend()
    save_figure(fig, output_base)
    plt.close(fig)


def plot_relative_degradation(degradation_df: pd.DataFrame, labels: dict[str, str], output_base: Path) -> None:
    """Plot relative MD degradation bars for E, sigma_y, and epsilon_f."""
    apply_publication_style()
    damaged = degradation_df.loc[degradation_df["sample_id"] != "pristine"].copy()
    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(damaged))
    width = 0.18
    ax.bar([i - 1.5 * width for i in x], damaged["D_E"], width=width, label="D_E")
    ax.bar([i - 0.5 * width for i in x], damaged["D_sigma_y"], width=width, label="D_sigma_y")
    ax.bar([i + 0.5 * width for i in x], damaged["D_sigma_max"], width=width, label="D_sigma_max")
    ax.bar([i + 1.5 * width for i in x], damaged["D_epsilon_f"], width=width, label="D_epsilon_f")
    ax.set_xticks(list(x))
    ax.set_xticklabels([labels.get(sid, sid) for sid in damaged["sample_id"]])
    ax.set_ylabel("Relative degradation")
    ax.set_title("Relative degradation after MD pre-damage")
    ax.legend()
    save_figure(fig, output_base)
    plt.close(fig)


def run_from_config(config_path: str | Path) -> dict[str, Path | list[str]]:
    """Execute the MD post-processing workflow and return output paths."""
    config = load_yaml(config_path)
    param_df, degradation_df, curves, missing = batch_extract_parameters(config)

    output_cfg = config["output"]
    fig_dir = ensure_dir(ROOT / output_cfg["figures_dir"])
    table_dir = ensure_dir(ROOT / output_cfg["tables_dir"])
    data_dir = ensure_dir(ROOT / output_cfg.get("data_dir", "outputs/data"))

    labels = {sample_id: sample_cfg["label"] for sample_id, sample_cfg in config["samples"].items()}

    if param_df.empty:
        warnings.warn("No MD tensile files were found. Skipping MD parameter extraction outputs.")
        return {"missing_samples": missing}

    extracted_path = save_dataframe(param_df, table_dir / "md_extracted_parameters.csv")
    degradation_path = save_dataframe(degradation_df, table_dir / "md_degradation_factors.csv")

    for sample_id, curve in curves.items():
        save_dataframe(curve, data_dir / f"md_curve_{sample_id}.csv")

    plot_stress_strain(curves, labels, fig_dir / "md_stress_strain_comparison")
    plot_relative_degradation(degradation_df, labels, fig_dir / "md_relative_degradation_bar")

    return {
        "parameters_csv": extracted_path,
        "degradation_csv": degradation_path,
        "figure_dir": fig_dir,
        "missing_samples": missing,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "md_tensile.yaml"))
    args = parser.parse_args()
    run_from_config(args.config)


if __name__ == "__main__":
    main()
