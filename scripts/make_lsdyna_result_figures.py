#!/usr/bin/env python3
"""Generate thesis-ready LS-DYNA result figures."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.plotting import apply_publication_style, save_figure  # noqa: E402


ALL_CASES_METRICS = ROOT / "outputs" / "lsdyna_trial_runs" / "all_24_cases" / "lsdyna_24_case_metrics.csv"
STRENGTHENED_METRICS = ROOT / "outputs" / "lsdyna_trial_runs" / "strengthened_defect_cases" / "lsdyna_24_case_metrics.csv"
STRENGTHENED_VS_ORIGINAL = ROOT / "outputs" / "lsdyna_trial_runs" / "strengthened_defect_cases" / "strengthened_vs_original_comparison.csv"
FIG_DIR = ROOT / "outputs" / "figures"


def _format_metric_value(metric: str, value: float) -> str:
    if np.isnan(value):
        return "NA"
    if metric in {"failed_elements", "deleted_nodes"}:
        return f"{int(round(value))}"
    if metric == "absorbed_energy":
        return f"{value:.2e}"
    return f"{value:.3f}"


def make_all_cases_comparison_figure(df: pd.DataFrame) -> None:
    order = [
        (0.0, "center"),
        (0.0, "offset"),
        (4.0, "center"),
        (4.0, "offset"),
        (7.0, "center"),
        (7.0, "offset"),
    ]
    case_order = [
        "case_A_pristine",
        "case_B_material_degraded",
        "case_C_geometric_defect",
        "case_D_full_coupling",
    ]
    short_case = {
        "case_A_pristine": "A",
        "case_B_material_degraded": "B",
        "case_C_geometric_defect": "C",
        "case_D_full_coupling": "D",
    }
    metric_labels = {
        "failed_elements": "Failed elements",
        "deleted_nodes": "Deleted nodes",
        "max_displacement": "Max displacement",
        "absorbed_energy": "Absorbed energy",
    }

    matrices: dict[str, np.ndarray] = {}
    for metric in metric_labels:
        mat = np.full((len(order), len(case_order)), np.nan)
        for i, (lam, impact) in enumerate(order):
            subset = df[(df["lambda_value"] == lam) & (df["impact_position"] == impact)]
            for j, case_id in enumerate(case_order):
                row = subset[subset["case_id"] == case_id]
                if not row.empty:
                    mat[i, j] = pd.to_numeric(row.iloc[0][metric], errors="coerce")
        matrices[metric] = mat

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    row_labels = [f"lambda={int(lam)}\n{impact}" for lam, impact in order]
    col_labels = [short_case[c] for c in case_order]

    for ax, (metric, label) in zip(axes, metric_labels.items()):
        data = matrices[metric]
        cmap = plt.cm.Blues.copy()
        cmap.set_bad(color="#f2f2f2")
        finite = data[np.isfinite(data)]
        vmax = max(float(np.nanmax(finite)), 1.0) if finite.size else 1.0
        im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=0.0, vmax=vmax)
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_xticklabels(col_labels, fontweight="bold")
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_yticklabels(row_labels)
        ax.set_title(label)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(
                    j,
                    i,
                    _format_metric_value(metric, data[i, j]),
                    ha="center",
                    va="center",
                    color="#111111",
                    fontsize=8.5,
                )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)

    fig.suptitle("24 LS-DYNA cases: A/B/C/D comparison", fontweight="bold", y=1.02)
    save_figure(fig, FIG_DIR / "lsdyna_24_cases_abcd_comparison")
    plt.close(fig)


def make_standard_vs_strengthened_figure(comp_df: pd.DataFrame) -> None:
    focus = comp_df[
        (comp_df["lambda_value"] == 7.0)
        & (comp_df["impact_position"] == "offset")
        & (comp_df["case_id"] == "case_D_full_coupling")
    ]
    if focus.empty:
        return
    row = focus.iloc[0]

    metrics = [
        ("failed_elements", "Failed elements"),
        ("deleted_nodes", "Deleted nodes"),
        ("max_displacement", "Max displacement"),
        ("absorbed_energy", "Absorbed energy"),
    ]
    before = np.array([row[f"{m}_original"] for m, _ in metrics], dtype=float)
    after = np.array([row[f"{m}_strengthened"] for m, _ in metrics], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    axes = axes.ravel()
    colors = ["#4C78A8", "#E45756"]
    for ax, (metric, label), b, a in zip(axes, metrics, before, after):
        ax.bar([0, 1], [b, a], color=colors, width=0.6)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Standard defect", "Strengthened defect"])
        ax.set_title(label)
        ax.text(0, b, _format_metric_value(metric, b), ha="center", va="bottom", fontsize=9)
        ax.text(1, a, _format_metric_value(metric, a), ha="center", va="bottom", fontsize=9)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Standard vs strengthened defect: lambda=7, offset, Case D", fontweight="bold", y=1.02)
    fig.text(
        0.5,
        0.01,
        "Strengthening the local defect increases displacement, energy absorption, failed elements, and node deletion.",
        ha="center",
        fontsize=10,
    )
    save_figure(fig, FIG_DIR / "lsdyna_standard_vs_strengthened_defect")
    plt.close(fig)


def make_material_degradation_mechanism_figure(all_df: pd.DataFrame, strong_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_axis_off()

    boxes = {
        "A": (0.08, 0.58, 0.22, 0.22),
        "B": (0.40, 0.58, 0.22, 0.22),
        "C": (0.08, 0.18, 0.22, 0.22),
        "D": (0.72, 0.38, 0.22, 0.22),
    }
    colors = {"A": "#d9edf7", "B": "#fde0dd", "C": "#e5f5e0", "D": "#fdd0a2"}

    subset = all_df[(all_df["lambda_value"] == 7.0) & (all_df["impact_position"] == "offset")]
    strong_subset = strong_df[(strong_df["lambda_value"] == 7.0) & (strong_df["impact_position"] == "offset")]
    map_df = {r["case_id"]: r for _, r in subset.iterrows()}
    strong_map = {r["case_id"]: r for _, r in strong_subset.iterrows()}

    text_map = {
        "A": "Case A\nPristine\nNo damage\nNo defect",
        "B": (
            "Case B\nMaterial degraded\n"
            f"failed={int(map_df['case_B_material_degraded']['failed_elements'])}\n"
            f"disp={map_df['case_B_material_degraded']['max_displacement']:.3f}"
        ),
        "C": (
            "Case C\nGeometry only\n"
            f"failed={int(map_df['case_C_geometric_defect']['failed_elements'])}\n"
            f"disp={map_df['case_C_geometric_defect']['max_displacement']:.3f}"
        ),
        "D": (
            "Case D\nMaterial + defect\n"
            f"std failed={int(map_df['case_D_full_coupling']['failed_elements'])}\n"
            f"enh failed={int(strong_map['case_D_full_coupling']['failed_elements'])}"
        ),
    }

    for key, (x, y, w, h) in boxes.items():
        rect = Rectangle((x, y), w, h, facecolor=colors[key], edgecolor="#333333", lw=1.5)
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h / 2,
            text_map[key],
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold" if key == "D" else None,
        )

    def arrow(start, end, label):
        patch = FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=18, linewidth=2, color="#444444")
        ax.add_patch(patch)
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        ax.text(mx, my + 0.04, label, ha="center", va="center", fontsize=11)

    arrow((0.30, 0.69), (0.40, 0.69), "A -> B\nE, sigma_y, epsilon_f degrade")
    arrow((0.19, 0.58), (0.19, 0.40), "A -> C\nedge_notch added")
    arrow((0.62, 0.64), (0.72, 0.50), "B -> D\nweakened plate + defect")

    ax.text(0.5, 0.93, "Material degradation remains the dominant weakening path", ha="center", fontsize=15, fontweight="bold")
    ax.text(
        0.5,
        0.08,
        "Reading: A -> B triggers failure, A -> C mainly increases local response, and B -> D shows additional amplification after defect strengthening.",
        ha="center",
        fontsize=10,
    )

    save_figure(fig, FIG_DIR / "lsdyna_material_degradation_dominant_mechanism")
    plt.close(fig)


def make_failure_amplification_schematic() -> None:
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.set_axis_off()

    plate = Rectangle((1.0, 1.7), 7.2, 0.7, facecolor="#d9e2ef", edgecolor="#2c3e50", lw=2)
    ax.add_patch(plate)

    projectile = Circle((4.6, 4.0), 0.35, facecolor="#7f8c8d", edgecolor="#1f2d3a", lw=1.5)
    ax.add_patch(projectile)
    ax.add_patch(FancyArrowPatch((4.6, 3.5), (4.6, 2.45), arrowstyle="simple", mutation_scale=18, color="#34495e"))

    notch = Polygon([[5.4, 2.4], [6.0, 2.4], [5.85, 1.7], [5.55, 1.7]], closed=True, facecolor="white", edgecolor="#c0392b", lw=2)
    ax.add_patch(notch)

    xs = np.linspace(4.3, 7.5, 200)
    ax.plot(xs, 2.55 + 0.18 * np.sin(8 * (xs - 4.3)) * np.exp(-0.35 * (xs - 4.3)), color="#8e44ad", lw=2)
    ax.plot(xs, 1.55 - 0.16 * np.sin(8 * (xs - 4.3)) * np.exp(-0.35 * (xs - 4.3)), color="#e67e22", lw=2)

    ax.text(4.6, 4.45, "Offset projectile", ha="center", fontsize=11, fontweight="bold")
    ax.text(4.0, 3.15, "Impact loading", ha="center", fontsize=10)
    ax.text(5.7, 2.9, "edge_notch", ha="center", fontsize=11, color="#c0392b", fontweight="bold")
    ax.text(6.9, 2.85, "Boundary / reflection-wave\nsuperposition zone", ha="center", fontsize=10, color="#8e44ad")
    ax.text(2.0, 2.8, "Degraded Kapton plate", ha="left", fontsize=11)
    ax.text(
        5.0,
        0.8,
        "Failure amplification path:\nDegraded material + local edge_notch + offset impact + reflected stress waves",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )

    save_figure(fig, FIG_DIR / "lsdyna_failure_amplification_schematic")
    plt.close(fig)


def main() -> None:
    apply_publication_style()
    all_df = pd.read_csv(ALL_CASES_METRICS)
    strong_df = pd.read_csv(STRENGTHENED_METRICS)
    comp_df = pd.read_csv(STRENGTHENED_VS_ORIGINAL)

    make_all_cases_comparison_figure(all_df)
    make_standard_vs_strengthened_figure(comp_df)
    make_material_degradation_mechanism_figure(all_df, strong_df)
    make_failure_amplification_schematic()

    print(FIG_DIR / "lsdyna_24_cases_abcd_comparison.png")
    print(FIG_DIR / "lsdyna_standard_vs_strengthened_defect.png")
    print(FIG_DIR / "lsdyna_material_degradation_dominant_mechanism.png")
    print(FIG_DIR / "lsdyna_failure_amplification_schematic.png")


if __name__ == "__main__":
    main()
