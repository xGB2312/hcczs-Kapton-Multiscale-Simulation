"""Run the 2D Monte Carlo AO erosion workflow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.io_utils import ensure_dir, load_yaml, save_dataframe
from mc_erosion.erosion_2d import simulate_erosion_2d
from mc_erosion.metrics import build_equivalent_defect_row, history_to_dataframe
from mc_erosion.visualization import plot_2d_cross_section, plot_2d_metric_curves, plot_2d_snapshot_comparison


def _update_lsdyna_equivalent_file(output_data_dir: Path, row: dict[str, object]) -> Path:
    path = output_data_dir / "lsdyna_equivalent_defect_params.csv"
    new_df = pd.DataFrame([row])
    if path.exists():
        existing = pd.read_csv(path)
        merged = pd.concat([existing, new_df], ignore_index=True)
        merged = merged.drop_duplicates(subset="case_id", keep="last")
    else:
        merged = new_df
    save_dataframe(merged, path)
    return path


def run_from_config(config_path: str | Path) -> dict[str, Path]:
    """Execute the 2D MC workflow and return the key output paths."""
    config = load_yaml(config_path)
    result = simulate_erosion_2d(config)

    output_root = ensure_dir(ROOT / config.get("output_dir", "outputs"))
    data_dir = ensure_dir(output_root / "data")
    fig_dir = ensure_dir(output_root / "figures")

    history_df = history_to_dataframe(result["history"])
    metrics_path = save_dataframe(history_df, data_dir / "mc_2d_metrics.csv")

    final_metrics = history_df.iloc[-1].to_dict()
    defect_row = build_equivalent_defect_row(
        case_id=str(config.get("case_id", config.get("case_name", "mc_2d_case"))),
        final_metrics=final_metrics,
        defect_type="undercut_pit_2d",
    )
    defect_path = _update_lsdyna_equivalent_file(data_dir, defect_row)

    plot_2d_cross_section(result["grid"], fig_dir / "mc_2d_cross_section_final", "2D AO erosion cross-section")
    plot_2d_snapshot_comparison(result["snapshots"], fig_dir / "mc_2d_snapshot_comparison")
    plot_2d_metric_curves(history_df, fig_dir / "mc_2d_metric_curves")

    return {
        "metrics_csv": metrics_path,
        "defect_csv": defect_path,
        "figure_dir": fig_dir,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "mc_erosion_2d.yaml"))
    args = parser.parse_args()
    run_from_config(args.config)


if __name__ == "__main__":
    main()
