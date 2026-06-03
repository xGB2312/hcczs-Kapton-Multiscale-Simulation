"""Stress-strain processing and parameter extraction for MD tensile curves."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from scipy.signal import savgol_filter
except Exception:  # pragma: no cover
    def savgol_filter(data: np.ndarray, window_length: int, polyorder: int) -> np.ndarray:
        kernel = np.ones(window_length) / window_length
        return np.convolve(data, kernel, mode="same")


def standardize_stress_strain(df: pd.DataFrame, stress_column: str = "stress_xx") -> pd.DataFrame:
    """Return a standardized tensile curve with step, strain, and selected stress."""
    out = df.copy()
    out.columns = [str(col).strip().lower() for col in out.columns]
    stress_column = stress_column.lower()
    required = ["step", "strain", stress_column]
    missing = [col for col in required if col not in out.columns]
    if missing:
        raise KeyError(f"Missing columns for stress-strain processing: {missing}")

    curve = pd.DataFrame(
        {
            "step": pd.to_numeric(out["step"], errors="coerce"),
            "strain": pd.to_numeric(out["strain"], errors="coerce"),
            "stress": pd.to_numeric(out[stress_column], errors="coerce"),
        }
    ).dropna()
    return curve.sort_values("strain").reset_index(drop=True)


def smooth_stress_curve(curve: pd.DataFrame, enabled: bool = True, window: int = 21, polyorder: int = 3) -> pd.DataFrame:
    """Smooth the MD stress curve for stable parameter extraction."""
    out = curve.copy()
    if not enabled or len(out) < 5:
        out["stress_smooth"] = out["stress"]
        return out

    window = min(window, len(out) if len(out) % 2 == 1 else len(out) - 1)
    window = max(5, window)
    if window % 2 == 0:
        window -= 1
    if window <= polyorder:
        window = polyorder + 3
        if window % 2 == 0:
            window += 1
    window = min(window, len(out) if len(out) % 2 == 1 else len(out) - 1)

    if window >= 5:
        out["stress_smooth"] = savgol_filter(out["stress"].to_numpy(), window_length=window, polyorder=min(polyorder, window - 2))
    else:
        out["stress_smooth"] = out["stress"]
    return out


def detect_elastic_region(curve: pd.DataFrame, strain_min: float, strain_max: float) -> pd.DataFrame:
    """Select the configured elastic fitting interval."""
    subset = curve[(curve["strain"] >= strain_min) & (curve["strain"] <= strain_max)].copy()
    if len(subset) < 3:
        subset = curve.iloc[: max(5, min(len(curve), 10))].copy()
    return subset


def estimate_modulus(curve: pd.DataFrame, strain_min: float, strain_max: float) -> tuple[float, float, pd.DataFrame]:
    """Estimate elastic modulus from the configured elastic interval."""
    elastic = detect_elastic_region(curve, strain_min, strain_max)
    slope, intercept = np.polyfit(elastic["strain"], elastic["stress_smooth"], 1)
    return float(slope), float(intercept), elastic


def estimate_offset_yield_strength(curve: pd.DataFrame, modulus: float, intercept: float, offset_strain: float) -> float:
    """Estimate yield strength using a 0.2% style offset method."""
    offset_line = modulus * (curve["strain"] - offset_strain) + intercept
    diff = curve["stress_smooth"] - offset_line
    crossing = np.where(diff >= 0)[0]
    if len(crossing) == 0:
        return float(curve["stress_smooth"].iloc[0])
    return float(curve["stress_smooth"].iloc[crossing[0]])


def estimate_failure_strain(curve: pd.DataFrame, drop_fraction: float = 0.8) -> tuple[float, float]:
    """Estimate failure strain from the post-peak stress drop."""
    stress = curve["stress_smooth"].to_numpy()
    strain = curve["strain"].to_numpy()
    peak_idx = int(np.argmax(stress))
    sigma_max = float(stress[peak_idx])
    threshold = sigma_max * drop_fraction
    below = np.where(stress[peak_idx:] <= threshold)[0]
    epsilon_f = float(strain[peak_idx + below[0]]) if len(below) else float(strain[-1])
    return sigma_max, epsilon_f


def compute_toughness(curve: pd.DataFrame) -> float:
    """Compute tensile toughness as the stress-strain integral area."""
    return float(np.trapezoid(curve["stress_smooth"], curve["strain"]))


def extract_curve_parameters(
    df: pd.DataFrame,
    stress_column: str = "stress_xx",
    elastic_strain_cap: float = 0.03,
    elastic_strain_min: float = 0.0,
    failure_drop_fraction: float = 0.8,
    use_yield_offset: bool = True,
    offset_strain: float = 0.002,
    smoothing_enabled: bool = True,
    smoothing_window: int = 21,
    smoothing_polyorder: int = 3,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Extract E, sigma_max, sigma_y, epsilon_f, and toughness from a tensile curve."""
    curve = standardize_stress_strain(df, stress_column=stress_column)
    curve = smooth_stress_curve(curve, enabled=smoothing_enabled, window=smoothing_window, polyorder=smoothing_polyorder)

    modulus, intercept, elastic_region = estimate_modulus(curve, elastic_strain_min, elastic_strain_cap)
    if use_yield_offset:
        sigma_y = estimate_offset_yield_strength(curve, modulus, intercept, offset_strain)
    else:
        sigma_y = float(elastic_region["stress_smooth"].iloc[-1])
    sigma_max, epsilon_f = estimate_failure_strain(curve, drop_fraction=failure_drop_fraction)
    toughness = compute_toughness(curve)

    params = {
        "E": max(modulus, 0.0),
        "intercept": intercept,
        "sigma_max": max(sigma_max, 0.0),
        "sigma_y": max(sigma_y, 0.0),
        "epsilon_f": max(epsilon_f, 0.0),
        "toughness": max(toughness, 0.0),
    }
    return curve, params
