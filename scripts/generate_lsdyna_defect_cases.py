"""Generate the final LS-DYNA case matrix, defect parameters, and keyword snippets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.io_utils import ensure_dir, load_yaml, save_dataframe
from common.plotting import apply_publication_style, save_figure
from lsdyna_mapping.defect_geometry import build_regularized_defect_library, build_surface_patch
from lsdyna_mapping.keyword_writer import write_case_keyword_files
from lsdyna_mapping.material_mapping import build_case_matrix, infer_damage_inputs_from_md, load_md_material_context


def plot_defect_schematics(defect_library: pd.DataFrame, plate_cfg: dict[str, float], output_base: Path) -> None:
    """Plot thesis-style schematic surfaces for the representative defect library."""
    apply_publication_style()
    target_types = ["pristine_surface", "circular_pit", "edge_notch", "random_multi_pit"]
    subset = defect_library.set_index("defect_type").loc[target_types].reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.ravel()
    for ax, (_, row) in zip(axes, subset.iterrows()):
        xx, yy, zz = build_surface_patch(row, plate_cfg)
        image = ax.contourf(xx, yy, zz, levels=20, cmap="viridis")
        ax.set_title(row["defect_type"])
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        note = (
            f"h_max = {row['h_max_mm']:.4f} mm\n"
            f"r_eq = {row['r_eq_mm']:.4f} mm\n"
            f"undercut_length = {row['undercut_length_mm']:.4f} mm\n"
            f"Ra = {row['Ra_mm']:.4f} mm"
        )
        ax.text(0.03, 0.03, note, transform=ax.transAxes, fontsize=9, va="bottom", ha="left", bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    save_figure(fig, output_base)
    plt.close(fig)


def run_from_config(config_path: str | Path) -> dict[str, Path]:
    """Execute the final LS-DYNA mapping workflow and return key outputs."""
    config = load_yaml(config_path)
    output_root = ensure_dir(ROOT / config.get("output_dir", "outputs"))

    defect_df = pd.read_csv(ROOT / config["defect_metrics_csv"])
    representative_case = config.get("representative_case_id", "")
    if representative_case:
        defect_row = defect_df.loc[defect_df["case_id"] == representative_case].iloc[0]
    else:
        defect_row = defect_df.iloc[-1]

    defect_library = build_regularized_defect_library(defect_row, config["plate"], random_seed=int(config.get("random_seed", 42)))
    representative_defect_type = config["representative_defect_type"]
    rep_geom = defect_library.loc[defect_library["defect_type"] == representative_defect_type].iloc[0]
    representative_metrics = pd.Series(
        {
            "max_pit_depth": float(rep_geom["h_max_mm"]) * 1000.0,
            "equivalent_pit_radius": float(rep_geom["r_eq_mm"]) * 1000.0,
            "undercut_length": float(rep_geom["undercut_length_mm"]) * 1000.0,
            "roughness_Ra": float(rep_geom["Ra_mm"]) * 1000.0,
            "roughness_Rq": float(defect_row.get("roughness_Rq", defect_row.get("roughness_Ra", 0.0))),
        }
    )

    pristine_props, md_degradation_df = load_md_material_context(
        ROOT / config["md_parameters_csv"],
        ROOT / config["md_degradation_csv"],
    )
    damage_inputs = infer_damage_inputs_from_md(md_degradation_df)

    case_matrix, material_cards = build_case_matrix(
        lambda_values=config["lambda_values"],
        impact_positions=config["impact_positions"],
        representative_defect_type=representative_defect_type,
        defect_row=representative_metrics,
        damage_inputs=damage_inputs,
        pristine_props=pristine_props,
    )

    table_dir = ensure_dir(output_root / "tables")
    fig_dir = ensure_dir(output_root / "figures")
    keyword_dir = ensure_dir(output_root / "lsdyna_keywords")

    case_matrix_path = save_dataframe(case_matrix, table_dir / "lsdyna_case_matrix.csv")
    material_cards_path = save_dataframe(material_cards, table_dir / "lsdyna_material_cards.csv")
    defect_params_path = save_dataframe(defect_library, table_dir / "lsdyna_defect_parameters.csv")
    write_case_keyword_files(
        case_matrix=case_matrix,
        material_cards=material_cards,
        defect_params=rep_geom,
        output_dir=keyword_dir,
        density=float(config["material_defaults"]["density"]),
        poisson=float(config["material_defaults"]["poisson"]),
    )
    plot_defect_schematics(defect_library, config["plate"], fig_dir / "lsdyna_defect_schematics")

    return {
        "case_matrix_csv": case_matrix_path,
        "material_cards_csv": material_cards_path,
        "defect_parameters_csv": defect_params_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "lsdyna_defect.yaml"))
    args = parser.parse_args()
    run_from_config(args.config)


if __name__ == "__main__":
    main()
