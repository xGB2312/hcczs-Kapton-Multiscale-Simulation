"""Batch extraction of MD tensile parameters and degradation factors."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from md_tensile.parse_lammps import load_tensile_dataframe
from md_tensile.stress_strain import extract_curve_parameters


def _iter_sample_items(config: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Return sample entries while preserving YAML order."""
    samples = config["samples"]
    if isinstance(samples, dict):
        return list(samples.items())
    return [(sample["sample_id"], sample) for sample in samples]


def _load_existing_samples(config: dict[str, Any]) -> tuple[list[tuple[str, dict[str, Any], pd.DataFrame]], list[str]]:
    """Load all available tensile files and collect missing sample ids."""
    columns_cfg = config["columns"]
    stress_col = columns_cfg["stress"]
    loaded: list[tuple[str, dict[str, Any], pd.DataFrame]] = []
    missing: list[str] = []

    for sample_id, sample_cfg in _iter_sample_items(config):
        path = Path(sample_cfg["path"])
        if not path.exists():
            missing.append(sample_id)
            continue
        df = load_tensile_dataframe(path, stress_column=stress_col)
        loaded.append((sample_id, sample_cfg, df))

    return loaded, missing


def batch_extract_parameters(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], list[str]]:
    """Extract tensile parameters for all available MD samples.

    Returns
    -------
    parameters_df, degradation_df, curves_dict, missing_sample_ids
    """
    loaded, missing = _load_existing_samples(config)
    if missing:
        warnings.warn(
            "Missing MD tensile files for samples: "
            + ", ".join(missing)
            + ". MD extraction will proceed only on available files."
        )

    if not loaded:
        return pd.DataFrame(), pd.DataFrame(), {}, missing

    elastic_min = float(config["elastic_fit_range"]["min"])
    elastic_max = float(config["elastic_fit_range"]["max"])
    failure_drop_fraction = float(config.get("failure_drop_fraction", 0.8))
    smoothing_cfg = config.get("smoothing", {})
    smoothing_window = int(smoothing_cfg.get("window", 21))
    smoothing_polyorder = int(smoothing_cfg.get("polyorder", 3))
    stress_column = config["columns"]["stress"]
    stress_unit = config["units"]["stress"]
    strain_unit = config["units"]["strain"]

    parameter_rows: list[dict[str, float | str]] = []
    curves: dict[str, pd.DataFrame] = {}

    for sample_id, sample_cfg, raw_df in loaded:
        curve, params = extract_curve_parameters(
            raw_df,
            stress_column=stress_column,
            elastic_strain_cap=elastic_max,
            elastic_strain_min=elastic_min,
            failure_drop_fraction=failure_drop_fraction,
            use_yield_offset=bool(config["yield_offset"]["enabled"]),
            offset_strain=float(config["yield_offset"]["offset_strain"]),
            smoothing_enabled=bool(smoothing_cfg.get("enabled", True)),
            smoothing_window=smoothing_window,
            smoothing_polyorder=smoothing_polyorder,
        )
        curves[sample_id] = curve
        parameter_rows.append(
            {
                "sample_id": sample_id,
                "label": sample_cfg["label"],
                "E": params["E"],
                "sigma_y": params["sigma_y"],
                "sigma_max": params["sigma_max"],
                "epsilon_f": params["epsilon_f"],
                "toughness": params["toughness"],
                "elastic_fit_min": elastic_min,
                "elastic_fit_max": elastic_max,
                "stress_unit": stress_unit,
                "strain_unit": strain_unit,
            }
        )

    param_df = pd.DataFrame(parameter_rows)
    if "pristine" not in param_df["sample_id"].values:
        warnings.warn("Pristine sample missing; degradation factors cannot be computed.")
        return param_df, pd.DataFrame(), curves, missing

    pristine = param_df.loc[param_df["sample_id"] == "pristine"].iloc[0]
    degradation_rows: list[dict[str, float | str]] = []
    for _, row in param_df.iterrows():
        degradation_rows.append(
            {
                "sample_id": row["sample_id"],
                "D_E": max(0.0, min(1.0, 1.0 - float(row["E"]) / float(pristine["E"]))),
                "D_sigma_y": max(0.0, min(1.0, 1.0 - float(row["sigma_y"]) / float(pristine["sigma_y"]))),
                "D_sigma_max": max(0.0, min(1.0, 1.0 - float(row["sigma_max"]) / float(pristine["sigma_max"]))),
                "D_epsilon_f": max(0.0, min(1.0, 1.0 - float(row["epsilon_f"]) / float(pristine["epsilon_f"]))),
                "D_toughness": max(0.0, min(1.0, 1.0 - float(row["toughness"]) / float(pristine["toughness"]))),
                "reference_sample": "pristine",
            }
        )
    degradation_df = pd.DataFrame(degradation_rows)
    return param_df, degradation_df, curves, missing
