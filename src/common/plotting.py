"""Plotting helpers used across workflows."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.constants import DEFAULT_DPI
from common.io_utils import ensure_dir


def apply_publication_style() -> None:
    """Apply a simple clean plotting style for thesis figures."""
    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": False,
            "figure.dpi": DEFAULT_DPI,
        }
    )


def save_figure(fig: plt.Figure, output_base: str | Path, dpi: int = DEFAULT_DPI) -> tuple[Path, Path]:
    """Save a figure as both PNG and PDF."""
    output_base = Path(output_base)
    ensure_dir(output_base.parent)
    png_path = output_base.with_suffix(".png")
    pdf_path = output_base.with_suffix(".pdf")
    fig.tight_layout()
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=dpi, bbox_inches="tight")
    return png_path, pdf_path
