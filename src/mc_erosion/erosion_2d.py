"""2D Monte Carlo atomic oxygen undercut erosion model."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from tqdm import trange
except Exception:  # pragma: no cover - fallback for bare environments
    def trange(*args, **kwargs):
        """Fallback progress iterator when tqdm is unavailable."""
        return range(*args)

from mc_erosion.metrics import compute_2d_metrics, flood_fill_top_connected_void


def _top_void_neighbor_count(top_void: np.ndarray) -> np.ndarray:
    """Count the number of top-connected void neighbours around each cell."""
    counts = np.zeros_like(top_void, dtype=int)
    counts[0, :] += 1
    counts[1:, :] += top_void[:-1, :]
    counts[:-1, :] += top_void[1:, :]
    counts[:, 1:] += top_void[:, :-1]
    counts[:, :-1] += top_void[:, 1:]
    return counts


def _exposed_material_cells(grid: np.ndarray, top_void: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exposed material coordinates and their edge-neighbour counts."""
    material = grid == 1
    counts = _top_void_neighbor_count(top_void)
    exposed = material & (counts > 0)
    rows, cols = np.where(exposed)
    return rows.astype(int), cols.astype(int), counts[rows, cols].astype(float)


def _apply_pinhole_mask(grid: np.ndarray, config: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    if not config.get("pinhole_enabled", False):
        return grid

    nx = grid.shape[1]
    radius = int(config.get("pinhole_radius", 2))
    count = int(config.get("pinhole_count", 0))
    positions = config.get("pinhole_positions", [])

    centers: list[tuple[int, int]] = []
    for pos in positions:
        if isinstance(pos, (list, tuple)) and len(pos) == 2:
            centers.append((int(pos[0]), int(pos[1])))
    while len(centers) < count:
        centers.append((int(rng.integers(radius, max(radius + 1, nx - radius))), radius))

    for cx, cz in centers[:count]:
        zz, xx = np.ogrid[: grid.shape[0], : grid.shape[1]]
        mask = (xx - cx) ** 2 + (zz - cz) ** 2 <= radius**2
        grid[mask] = 0
    return grid


def simulate_erosion_2d(config: dict[str, Any], progress: bool = True) -> dict[str, Any]:
    """Run a grid-based 2D MC AO erosion simulation with undercutting.

    Notes
    -----
    This is an engineering-equivalent morphology model intended for comparing
    relative erosion trends and defect evolution, not for absolute orbit-life
    prediction.
    """
    grid_width = int(config["grid_width"])
    grid_height = int(config["grid_height"])
    num_steps = int(config["num_steps"])
    ao_events_per_step = int(config["ao_events_per_step"])
    p_erosion = float(config["p_erosion"])
    p_undercut = float(config["p_undercut"])
    edge_factor = float(config["edge_factor"])
    erosion_increment = max(1, int(round(float(config.get("erosion_increment", 1.0)))))
    save_interval = int(config.get("save_interval", 10))
    dx = float(config.get("cell_size_x", 1.0))
    dz = float(config.get("cell_size_z", 1.0))
    rng = np.random.default_rng(int(config["random_seed"]))

    grid = np.ones((grid_height, grid_width), dtype=np.uint8)
    initial_grid = grid.copy()
    grid = _apply_pinhole_mask(grid, config, rng)

    snapshots: dict[int, np.ndarray] = {0: grid.copy()}
    history: list[dict[str, float]] = []

    iterator = trange(num_steps, desc="MC 2D erosion") if progress else range(num_steps)
    for step in iterator:
        for _ in range(ao_events_per_step):
            top_void = flood_fill_top_connected_void(grid)
            exposed_z, exposed_x, edge_counts = _exposed_material_cells(grid, top_void)
            if exposed_z.size == 0:
                break

            weights = 1.0 + edge_factor * edge_counts
            weights /= weights.sum()

            choice = int(rng.choice(np.arange(exposed_z.size), p=weights))
            z = int(exposed_z[choice])
            x = int(exposed_x[choice])
            edge_neighbors = float(edge_counts[choice])
            local_prob = min(1.0, p_erosion * (1.0 + edge_factor * edge_neighbors))

            if rng.random() < local_prob:
                for _dig in range(erosion_increment):
                    if grid[z, x] == 0:
                        break
                    grid[z, x] = 0
                    top_void = flood_fill_top_connected_void(grid)
                    count_map = _top_void_neighbor_count(top_void)
                    lateral_candidates = []
                    for dz_n, dx_n in ((0, -1), (0, 1), (1, 0)):
                        zz = z + dz_n
                        xx = x + dx_n
                        if 0 <= zz < grid_height and 0 <= xx < grid_width and grid[zz, xx] == 1:
                            lateral_candidates.append((zz, xx))
                    for zz, xx in lateral_candidates:
                        neighbor_edges = float(count_map[zz, xx])
                        undercut_prob = min(1.0, p_undercut * (1.0 + edge_factor * neighbor_edges))
                        if rng.random() < undercut_prob:
                            grid[zz, xx] = 0

        metrics = compute_2d_metrics(grid, dx=dx, dz=dz)
        metrics["step"] = step + 1
        history.append(metrics)
        if (step + 1) % save_interval == 0 or step == num_steps - 1:
            snapshots[step + 1] = grid.copy()

    return {
        "grid": grid,
        "initial_grid": initial_grid,
        "snapshots": snapshots,
        "history": history,
        "config": config,
        "cell_size_x": dx,
        "cell_size_z": dz,
    }
