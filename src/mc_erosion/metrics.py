"""Metric extraction helpers for Monte Carlo AO erosion simulations."""

from __future__ import annotations

from collections import deque
from math import pi
from typing import Any

import numpy as np
import pandas as pd


def flood_fill_top_connected_void(grid: np.ndarray) -> np.ndarray:
    """Return the void region connected to the top boundary.

    Parameters
    ----------
    grid:
        Binary material grid with shape ``(nz, nx)``. A value of ``1`` means
        material exists and ``0`` means the cell has been eroded away.
    """
    nz, nx = grid.shape
    empty = grid == 0
    connected = np.zeros_like(empty, dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    for x in range(nx):
        if empty[0, x]:
            connected[0, x] = True
            queue.append((0, x))

    while queue:
        z, x = queue.popleft()
        for dz, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            zz = z + dz
            xx = x + dx
            if 0 <= zz < nz and 0 <= xx < nx and empty[zz, xx] and not connected[zz, xx]:
                connected[zz, xx] = True
                queue.append((zz, xx))

    return connected


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    """Extract 4-neighbour connected components from a boolean mask."""
    visited = np.zeros_like(mask, dtype=bool)
    components: list[np.ndarray] = []
    nz, nx = mask.shape

    for start in zip(*np.where(mask)):
        if visited[start]:
            continue
        queue: deque[tuple[int, int]] = deque([start])
        coords: list[tuple[int, int]] = []
        visited[start] = True

        while queue:
            z, x = queue.popleft()
            coords.append((z, x))
            for dz, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                zz = z + dz
                xx = x + dx
                if 0 <= zz < nz and 0 <= xx < nx and mask[zz, xx] and not visited[zz, xx]:
                    visited[zz, xx] = True
                    queue.append((zz, xx))

        component = np.zeros_like(mask, dtype=bool)
        if coords:
            zz, xx = zip(*coords)
            component[list(zz), list(xx)] = True
        components.append(component)

    return components


def contiguous_span_length(mask_1d: np.ndarray, spacing: float) -> float:
    """Return the longest contiguous span length represented by a boolean row."""
    longest = 0
    current = 0
    for value in mask_1d.astype(bool):
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return float(longest * spacing)


def surface_depth_profile(grid: np.ndarray, dz: float) -> np.ndarray:
    """Convert a binary 2D material grid into a surface-depth profile."""
    nz, nx = grid.shape
    profile = np.zeros(nx, dtype=float)
    for x in range(nx):
        material_rows = np.where(grid[:, x] == 1)[0]
        profile[x] = nz * dz if material_rows.size == 0 else material_rows[0] * dz
    return profile


def compute_2d_metrics(grid: np.ndarray, dx: float, dz: float) -> dict[str, float]:
    """Compute thesis-oriented morphology metrics for a 2D erosion grid."""
    top_void = flood_fill_top_connected_void(grid)
    profile = surface_depth_profile(grid, dz)
    total_cells = grid.size
    removed_cells = int((grid == 0).sum())

    opening_width = contiguous_span_length(top_void[0], dx)
    max_internal_span = 0.0
    for row in top_void:
        max_internal_span = max(max_internal_span, contiguous_span_length(row, dx))
    undercut = max(0.0, max_internal_span - opening_width)

    eroded_columns = profile > 0
    pit_width = contiguous_span_length(eroded_columns, dx)

    ra = float(np.mean(np.abs(profile - profile.mean())))
    rq = float(np.sqrt(np.mean((profile - profile.mean()) ** 2)))

    return {
        "mean_erosion_depth": float(profile.mean()),
        "max_pit_depth": float(profile.max()),
        "pit_width": pit_width,
        "undercut_length": undercut,
        "material_loss_fraction": float(removed_cells / total_cells),
        "surface_roughness_Ra": ra,
        "surface_roughness_Rq": rq,
    }


def connected_components_8(mask: np.ndarray) -> list[np.ndarray]:
    """Extract 8-neighbour connected components from a 2D boolean mask."""
    visited = np.zeros_like(mask, dtype=bool)
    components: list[np.ndarray] = []
    ny, nx = mask.shape

    for start in zip(*np.where(mask)):
        if visited[start]:
            continue
        queue: deque[tuple[int, int]] = deque([start])
        coords: list[tuple[int, int]] = []
        visited[start] = True

        while queue:
            y, x = queue.popleft()
            coords.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    yy = y + dy
                    xx = x + dx
                    if 0 <= yy < ny and 0 <= xx < nx and mask[yy, xx] and not visited[yy, xx]:
                        visited[yy, xx] = True
                        queue.append((yy, xx))

        component = np.zeros_like(mask, dtype=bool)
        if coords:
            yy, xx = zip(*coords)
            component[list(yy), list(xx)] = True
        components.append(component)

    return components


def compute_3d_metrics(depth_map: np.ndarray, dx: float, dy: float, threshold: float) -> dict[str, float]:
    """Compute morphology metrics for a 3D AO pit field represented by a depth map."""
    max_depth = float(depth_map.max())
    mean_depth = float(depth_map.mean())
    ra = float(np.mean(np.abs(depth_map - mean_depth)))
    rq = float(np.sqrt(np.mean((depth_map - mean_depth) ** 2)))

    damage_threshold = max(threshold, 0.05 * max_depth)
    damaged = depth_map > damage_threshold
    components = connected_components_8(damaged)
    area = depth_map.size * dx * dy
    damaged_area = float(damaged.sum() * dx * dy)
    pit_density = float(len(components) / area) if area > 0 else 0.0
    damaged_fraction = float(damaged_area / area) if area > 0 else 0.0
    equivalent_radius = float(np.sqrt(damaged_area / pi)) if damaged_area > 0 else 0.0
    equivalent_depth = float(depth_map[damaged].mean()) if damaged.any() else 0.0

    return {
        "mean_depth": mean_depth,
        "max_depth": max_depth,
        "Ra": ra,
        "Rq": rq,
        "pit_density": pit_density,
        "damaged_area_fraction": damaged_fraction,
        "equivalent_defect_radius": equivalent_radius,
        "equivalent_defect_depth": equivalent_depth,
    }


def history_to_dataframe(history: list[dict[str, float]]) -> pd.DataFrame:
    """Convert a metric history list into a DataFrame."""
    return pd.DataFrame(history)


def build_equivalent_defect_row(case_id: str, final_metrics: dict[str, Any], defect_type: str) -> dict[str, Any]:
    """Map final MC metrics into LS-DYNA-friendly equivalent defect parameters."""
    return {
        "case_id": case_id,
        "mean_erosion_depth": float(final_metrics.get("mean_erosion_depth", final_metrics.get("mean_depth", 0.0))),
        "max_pit_depth": float(final_metrics.get("max_pit_depth", final_metrics.get("max_depth", 0.0))),
        "equivalent_pit_radius": float(
            final_metrics.get(
                "equivalent_pit_radius",
                final_metrics.get("equivalent_defect_radius", 0.5 * final_metrics.get("pit_width", 0.0)),
            )
        ),
        "undercut_length": float(final_metrics.get("undercut_length", 0.0)),
        "roughness_Ra": float(final_metrics.get("surface_roughness_Ra", final_metrics.get("Ra", 0.0))),
        "roughness_Rq": float(final_metrics.get("surface_roughness_Rq", final_metrics.get("Rq", 0.0))),
        "defect_type": defect_type,
    }
