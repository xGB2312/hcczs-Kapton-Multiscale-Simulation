"""Geometry utilities for regularized LS-DYNA defect mapping."""

from __future__ import annotations

from math import pi
from typing import Any

import numpy as np
import pandas as pd


def build_regularized_defect_library(
    defect_metrics_row: pd.Series,
    plate_cfg: dict[str, float],
    random_seed: int = 42,
) -> pd.DataFrame:
    """Generate regularized defect descriptors from MC-equivalent metrics."""
    rng = np.random.default_rng(random_seed)
    h_max = float(defect_metrics_row["max_pit_depth"]) * 1e-3
    r_eq = float(defect_metrics_row["equivalent_pit_radius"]) * 1e-3
    undercut = float(defect_metrics_row.get("undercut_length", 0.0)) * 1e-3
    ra = float(defect_metrics_row["roughness_Ra"]) * 1e-3

    rows = [
        {
            "defect_type": "pristine_surface",
            "h_max_mm": 0.0,
            "r_eq_mm": 0.0,
            "undercut_length_mm": 0.0,
            "Ra_mm": 0.0,
            "aspect_ratio": 0.0,
            "pit_count": 0,
        },
        {
            "defect_type": "circular_pit",
            "h_max_mm": h_max,
            "r_eq_mm": max(r_eq, 0.01),
            "undercut_length_mm": undercut,
            "Ra_mm": ra,
            "aspect_ratio": 1.0,
            "pit_count": 1,
        },
        {
            "defect_type": "elliptical_pit",
            "h_max_mm": 0.9 * h_max,
            "r_eq_mm": max(1.15 * r_eq, 0.01),
            "undercut_length_mm": undercut,
            "Ra_mm": ra,
            "aspect_ratio": 1.8,
            "pit_count": 1,
        },
        {
            "defect_type": "edge_notch",
            "h_max_mm": 0.85 * h_max,
            "r_eq_mm": max(0.75 * r_eq, 0.01),
            "undercut_length_mm": max(undercut, 0.3 * r_eq),
            "Ra_mm": ra,
            "aspect_ratio": 0.5,
            "pit_count": 1,
        },
        {
            "defect_type": "random_multi_pit",
            "h_max_mm": 0.65 * h_max,
            "r_eq_mm": max(0.55 * r_eq, 0.008),
            "undercut_length_mm": undercut,
            "Ra_mm": ra,
            "aspect_ratio": 1.0,
            "pit_count": int(rng.integers(4, 7)),
        },
    ]
    return pd.DataFrame(rows)


def build_surface_patch(case_row: pd.Series, plate_cfg: dict[str, float], n: int = 180) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a schematic surface patch for plotting defect shapes."""
    x = np.linspace(-plate_cfg["length_mm"] / 2.0, plate_cfg["length_mm"] / 2.0, n)
    y = np.linspace(-plate_cfg["width_mm"] / 2.0, plate_cfg["width_mm"] / 2.0, n)
    xx, yy = np.meshgrid(x, y)
    zz = np.zeros_like(xx)

    defect_type = case_row["defect_type"]
    h = float(case_row["h_max_mm"])
    r = float(case_row["r_eq_mm"])
    aspect = float(case_row["aspect_ratio"])

    if defect_type == "pristine_surface":
        return xx, yy, zz

    if defect_type == "circular_pit":
        radial = np.sqrt(xx**2 + yy**2)
        mask = radial <= r
        zz[mask] = -h * (1.0 - radial[mask] / max(r, 1e-9))
    elif defect_type == "elliptical_pit":
        rx = r * aspect
        ry = r / max(aspect, 1e-9)
        radial = (xx / max(rx, 1e-9)) ** 2 + (yy / max(ry, 1e-9)) ** 2
        mask = radial <= 1.0
        zz[mask] = -h * (1.0 - radial[mask])
    elif defect_type == "edge_notch":
        x0 = -plate_cfg["length_mm"] / 2.0
        radial = np.sqrt((xx - x0) ** 2 + yy**2)
        mask = radial <= r
        zz[mask] = -h * (1.0 - radial[mask] / max(r, 1e-9))
    elif defect_type == "random_multi_pit":
        count = int(case_row["pit_count"])
        offsets = np.linspace(-1.8 * r, 1.8 * r, count)
        for idx, offset in enumerate(offsets):
            y0 = ((-1) ** idx) * 0.6 * r
            radial = np.sqrt((xx - offset) ** 2 + (yy - y0) ** 2)
            mask = radial <= r
            zz[mask] += -h * (1.0 - radial[mask] / max(r, 1e-9))
    return xx, yy, zz
