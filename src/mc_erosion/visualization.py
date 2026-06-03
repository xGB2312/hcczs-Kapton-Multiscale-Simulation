"""Visualization helpers for 2D/3D AO erosion morphology."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from common.constants import FIGURE_SIZE_SQUARE, FIGURE_SIZE_TALL, FIGURE_SIZE_WIDE
from common.plotting import apply_publication_style, save_figure


def plot_2d_cross_section(grid: np.ndarray, output_base: str | Path, title: str) -> None:
    """Plot a single 2D erosion cross-section."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_WIDE)
    cmap = ListedColormap(["white", "#9e9e9e"])
    ax.imshow(grid, cmap=cmap, origin="upper", aspect="auto", interpolation="nearest")
    ax.set_xlabel("x direction")
    ax.set_ylabel("z direction")
    ax.set_title(title)
    save_figure(fig, output_base)
    plt.close(fig)


def plot_2d_snapshot_comparison(snapshots: dict[int, np.ndarray], output_base: str | Path) -> None:
    """Plot selected 2D erosion snapshots side-by-side."""
    apply_publication_style()
    steps = sorted(snapshots)
    fig, axes = plt.subplots(1, len(steps), figsize=(4 * len(steps), 5), sharey=True)
    if len(steps) == 1:
        axes = [axes]
    cmap = ListedColormap(["white", "#9e9e9e"])
    for ax, step in zip(axes, steps):
        ax.imshow(snapshots[step], cmap=cmap, origin="upper", aspect="auto", interpolation="nearest")
        ax.set_title(f"step = {step}")
        ax.set_xlabel("x")
    axes[0].set_ylabel("z")
    save_figure(fig, output_base)
    plt.close(fig)


def plot_3d_height_map(depth_map: np.ndarray, output_base: str | Path) -> None:
    """Plot a heatmap of the 3D erosion depth field."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_SQUARE)
    image = ax.imshow(depth_map, origin="lower", cmap="viridis", aspect="auto")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("3D AO pit heat map")
    fig.colorbar(image, ax=ax, label="Depth")
    save_figure(fig, output_base)
    plt.close(fig)


def plot_3d_surface(depth_map: np.ndarray, output_base: str | Path) -> None:
    """Plot the 3D AO erosion surface morphology."""
    apply_publication_style()
    fig = plt.figure(figsize=FIGURE_SIZE_TALL)
    ax = fig.add_subplot(111, projection="3d")
    yy, xx = np.indices(depth_map.shape)
    surf = ax.plot_surface(xx, yy, depth_map, cmap="viridis", linewidth=0, antialiased=True)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Depth")
    ax.set_title("3D AO surface pitting morphology")
    fig.colorbar(surf, ax=ax, shrink=0.75, pad=0.08, label="Depth")
    save_figure(fig, output_base)
    plt.close(fig)


def plot_2d_metric_curves(history_df: pd.DataFrame, output_base: str | Path) -> None:
    """Plot 2D morphology metrics versus erosion step."""
    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.ravel()
    curves = [
        ("max_pit_depth", "Max pit depth"),
        ("mean_erosion_depth", "Mean erosion depth"),
        ("surface_roughness_Rq", "Roughness Rq"),
        ("undercut_length", "Undercut length"),
    ]
    for ax, (col, title) in zip(axes, curves):
        ax.plot(history_df["step"], history_df[col], color="#1f77b4", linewidth=2.0)
        ax.set_title(title)
        ax.set_xlabel("Step")
        ax.set_ylabel(col)
    save_figure(fig, output_base)
    plt.close(fig)


def plot_3d_metric_curves(history_df: pd.DataFrame, output_base: str | Path) -> None:
    """Plot 3D morphology metrics versus erosion step."""
    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.ravel()
    curves = [
        ("max_depth", "Max pit depth"),
        ("mean_depth", "Mean erosion depth"),
        ("Rq", "Roughness Rq"),
        ("equivalent_defect_radius", "Equivalent defect radius"),
    ]
    for ax, (col, title) in zip(axes, curves):
        ax.plot(history_df["step"], history_df[col], color="#d62728", linewidth=2.0)
        ax.set_title(title)
        ax.set_xlabel("Step")
        ax.set_ylabel(col)
    save_figure(fig, output_base)
    plt.close(fig)
