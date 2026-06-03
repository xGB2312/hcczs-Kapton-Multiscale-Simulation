"""Utilities for reading LAMMPS tensile output files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_BASE_COLUMNS = [
    "step",
    "strain",
    "potential_energy",
    "temperature",
]

STRESS_COLUMN_CANDIDATES = ["stress_xx", "stress_yy", "stress_zz"]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to lower-case snake-case-like labels."""
    out = df.copy()
    out.columns = [str(col).strip().lower() for col in out.columns]
    return out


def parse_lammps_table(path: str | Path) -> pd.DataFrame:
    """Parse either CSV or whitespace-delimited LAMMPS tensile output.

    Parameters
    ----------
    path:
        Path to a CSV file or a plain-text table exported from LAMMPS.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
        lines = [line for line in text.splitlines() if line.strip()]

        thermo_start = None
        for idx, line in enumerate(lines):
            if line.strip().lower().startswith("step"):
                thermo_start = idx
                break

        if thermo_start is not None:
            header = lines[thermo_start].split()
            rows: list[list[str]] = []
            for line in lines[thermo_start + 1 :]:
                if line.startswith("Loop time") or line.startswith("ERROR"):
                    break
                values = line.split()
                if len(values) != len(header):
                    break
                rows.append(values)
            df = pd.DataFrame(rows, columns=header)
        else:
            df = pd.read_csv(path, sep=r"\s+", engine="python", comment="#")

    df = _normalize_columns(df)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(how="all").dropna(axis=0).reset_index(drop=True)
    return df


def validate_tensile_dataframe(df: pd.DataFrame, stress_column: str) -> pd.DataFrame:
    """Validate required tensile columns and return a cleaned DataFrame."""
    df = _normalize_columns(df).copy()
    stress_column = stress_column.lower()
    missing = [col for col in REQUIRED_BASE_COLUMNS if col not in df.columns]
    if stress_column not in df.columns:
        missing.append(stress_column)
    if missing:
        raise KeyError(f"Missing tensile columns: {missing}")

    keep_cols = REQUIRED_BASE_COLUMNS + [col for col in STRESS_COLUMN_CANDIDATES if col in df.columns]
    cleaned = df[keep_cols].dropna().sort_values("strain").reset_index(drop=True)
    return cleaned


def load_tensile_dataframe(path: str | Path, stress_column: str = "stress_xx") -> pd.DataFrame:
    """Load and validate a tensile output table."""
    return validate_tensile_dataframe(parse_lammps_table(path), stress_column=stress_column)


def generate_synthetic_lammps_case(case_cfg: dict[str, Any], random_seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic LAMMPS-like tensile dataset for demos and tests."""
    rng = np.random.default_rng(random_seed)
    n_points = int(case_cfg["n_points"])
    max_strain = float(case_cfg["max_strain"])
    modulus = float(case_cfg["modulus_gpa"]) * 1000.0
    yield_strain = float(case_cfg["yield_strain"])
    peak_strain = float(case_cfg["peak_strain"])
    peak_stress = float(case_cfg["peak_stress_mpa"])
    failure_strain = float(case_cfg.get("failure_strain", max_strain))
    residual_fraction = float(case_cfg.get("residual_fraction", 0.15))

    strain = np.linspace(0.0, max_strain, n_points)
    stress = np.zeros_like(strain)

    elastic_mask = strain <= yield_strain
    stress[elastic_mask] = modulus * strain[elastic_mask]

    hardening_mask = (strain > yield_strain) & (strain <= peak_strain)
    stress[hardening_mask] = np.interp(
        strain[hardening_mask],
        [yield_strain, peak_strain],
        [modulus * yield_strain, peak_stress],
    )

    softening_mask = strain > peak_strain
    stress[softening_mask] = np.interp(
        strain[softening_mask],
        [peak_strain, failure_strain, max_strain],
        [peak_stress, peak_stress * residual_fraction, peak_stress * residual_fraction * 0.8],
    )

    stress += rng.normal(0.0, peak_stress * 0.01, size=n_points)
    stress = np.clip(stress, a_min=0.0, a_max=None)

    potential_energy = -1000.0 + 120.0 * strain + rng.normal(0.0, 2.0, size=n_points)
    temperature = 300.0 + 15.0 * strain + rng.normal(0.0, 1.5, size=n_points)

    return pd.DataFrame(
        {
            "step": np.arange(n_points, dtype=int),
            "strain": strain,
            "stress_xx": stress,
            "stress_yy": stress * 0.08,
            "stress_zz": stress * 0.05,
            "potential_energy": potential_energy,
            "temperature": temperature,
        }
    )
