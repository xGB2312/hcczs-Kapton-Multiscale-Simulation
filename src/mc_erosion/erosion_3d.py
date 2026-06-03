"""3D Monte Carlo atomic oxygen pitting erosion model."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from tqdm import trange
except Exception:  # pragma: no cover - fallback for bare environments
    def trange(*args, **kwargs):
        """Fallback progress iterator when tqdm is unavailable."""
        return range(*args)

from mc_erosion.metrics import compute_3d_metrics


def _edge_enhancement(y: int, x: int, ny: int, nx: int) -> float:
    min_dist = min(x, y, nx - 1 - x, ny - 1 - y)
    max_dist = max(1.0, min(nx, ny) / 2.0)
    return float(1.0 - min_dist / max_dist)


def simulate_erosion_3d(config: dict[str, Any], progress: bool = True) -> dict[str, Any]:
    """Run a depth-field 3D AO erosion simulation with pit amplification."""
    grid_width = int(config["grid_width"])
    grid_height = int(config["grid_height"])
    num_steps = int(config["num_steps"])
    ao_events_per_step = int(config["ao_events_per_step"])
    p_erosion = float(config["p_erosion"])
    edge_factor = float(config["edge_factor"])
    erosion_increment = float(config["erosion_increment"])
    p_undercut = float(config.get("p_undercut", 0.0))
    save_interval = int(config.get("save_interval", 10))
    dx = float(config.get("cell_size_x", 1.0))
    dy = float(config.get("cell_size_y", 1.0))
    kernel_radius = int(config.get("kernel_radius", max(2, int(config.get("pinhole_radius", 2)))))
    rng = np.random.default_rng(int(config["random_seed"]))

    depth_map = np.zeros((grid_height, grid_width), dtype=float)
    snapshots: dict[int, np.ndarray] = {0: depth_map.copy()}
    history: list[dict[str, float]] = []

    yy, xx = np.mgrid[-kernel_radius : kernel_radius + 1, -kernel_radius : kernel_radius + 1]
    sigma = max(1.0, kernel_radius / 1.5)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= kernel.max()

    iterator = trange(num_steps, desc="MC 3D erosion") if progress else range(num_steps)
    for step in iterator:
        for _ in range(ao_events_per_step):
            x = int(rng.integers(0, grid_width))
            y = int(rng.integers(0, grid_height))

            y0 = max(0, y - kernel_radius)
            y1 = min(grid_height, y + kernel_radius + 1)
            x0 = max(0, x - kernel_radius)
            x1 = min(grid_width, x + kernel_radius + 1)

            ky0 = y0 - (y - kernel_radius)
            ky1 = ky0 + (y1 - y0)
            kx0 = x0 - (x - kernel_radius)
            kx1 = kx0 + (x1 - x0)
            local_depth = depth_map[y0:y1, x0:x1]
            deepening_factor = local_depth.mean() / max(erosion_increment, 1e-12)
            edge_boost = _edge_enhancement(y, x, grid_height, grid_width)
            local_prob = min(1.0, p_erosion * (1.0 + edge_factor * edge_boost + p_undercut * deepening_factor))

            if rng.random() < local_prob:
                local_kernel = kernel[ky0:ky1, kx0:kx1]
                pit_scale = erosion_increment * (1.0 + 0.25 * deepening_factor)
                depth_map[y0:y1, x0:x1] += pit_scale * local_kernel

        metrics = compute_3d_metrics(depth_map, dx=dx, dy=dy, threshold=erosion_increment)
        metrics["step"] = step + 1
        history.append(metrics)
        if (step + 1) % save_interval == 0 or step == num_steps - 1:
            snapshots[step + 1] = depth_map.copy()

    return {
        "depth_map": depth_map,
        "snapshots": snapshots,
        "history": history,
        "config": config,
        "cell_size_x": dx,
        "cell_size_y": dy,
    }
