"""Export LS-DYNA case packages for thesis-ready batch management."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.io_utils import ensure_dir, load_yaml, save_dataframe
from common.plotting import apply_publication_style, save_figure


CASE_LABELS = {
    "case_A_pristine": "Case A\nPristine baseline",
    "case_B_material_degraded": "Case B\nMaterial only",
    "case_C_geometric_defect": "Case C\nDefect only",
    "case_D_full_coupling": "Case D\nMaterial + defect",
}


def portable_path(path: Path) -> str:
    """Return a repo-relative path when possible, otherwise an absolute path."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def ensure_lsdyna_outputs(config_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load prerequisite LS-DYNA CSVs, regenerating them if needed."""
    config = load_yaml(config_path)
    output_root = ROOT / config.get("output_dir", "outputs")
    table_dir = output_root / "tables"
    case_matrix_path = table_dir / "lsdyna_case_matrix.csv"
    material_cards_path = table_dir / "lsdyna_material_cards.csv"
    defect_params_path = table_dir / "lsdyna_defect_parameters.csv"

    if not (case_matrix_path.exists() and material_cards_path.exists() and defect_params_path.exists()):
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "generate_lsdyna_defect_cases.py"), "--config", str(config_path)],
            check=True,
        )

    return (
        pd.read_csv(case_matrix_path),
        pd.read_csv(material_cards_path),
        pd.read_csv(defect_params_path),
    )


def build_input_k(case_row: pd.Series, material_row: pd.Series, defect_row: pd.Series) -> str:
    """Build a case-package LS-DYNA keyword fragment."""
    if bool(case_row["material_degradation"]):
        e_value = float(material_row["E"])
        sigma_y = float(material_row["sigma_y"])
        epsilon_f = float(material_row["epsilon_f"])
    else:
        e_value = float(material_row["E0"])
        sigma_y = float(material_row["sigma_y0"])
        epsilon_f = float(material_row["epsilon_f0"])

    etan = max(0.01 * e_value, 1e-6)
    h_max = float(defect_row["h_max_mm"]) if bool(case_row["geometric_defect"]) else 0.0
    r_eq = float(defect_row["r_eq_mm"]) if bool(case_row["geometric_defect"]) else 0.0
    undercut = float(defect_row["undercut_length_mm"]) if bool(case_row["geometric_defect"]) else 0.0
    ra = float(defect_row["Ra_mm"]) if bool(case_row["geometric_defect"]) else 0.0
    rq = float(case_row["roughness_Rq"]) * 1e-3 if bool(case_row["geometric_defect"]) else 0.0

    defect_note = {
        "circular_pit": "circular_pit should be built as a circular surface depression.",
        "edge_notch": "edge_notch should be built as an edge semi-circular notch / lateral undercut defect.",
        "random_multi_pit": "random_multi_pit should be built as a multi-pit roughened surface array.",
        "pristine_surface": "No geometric defect is applied in this package.",
    }[str(case_row["defect_type"])]

    lines = [
        "*KEYWORD",
        "$ keyword fragment / case package",
        f"$ case_id = {case_row['case_id']}",
        f"$ lambda_value = {case_row['lambda_value']}",
        f"$ impact_position = {case_row['impact_position']}",
        f"$ material_degradation = {bool(case_row['material_degradation'])}",
        f"$ geometric_defect = {bool(case_row['geometric_defect'])}",
        f"$ defect_type = {case_row['defect_type']}",
        "*MAT_PIECEWISE_LINEAR_PLASTICITY",
        "$ MID, RO, E, PR, SIGY, ETAN, FAIL",
        f"1001, 1.420000e-09, {e_value:.6f}, 0.340000, {sigma_y:.6f}, {etan:.6f}, {epsilon_f:.6f}",
        "$ Degraded property summary",
        f"$ E = {e_value:.6f}",
        f"$ sigma_y = {sigma_y:.6f}",
        f"$ epsilon_f = {epsilon_f:.6f}",
        "$ Defect parameters",
        f"$ h_max_mm = {h_max:.6f}",
        f"$ r_eq_mm = {r_eq:.6f}",
        f"$ undercut_length_mm = {undercut:.6f}",
        f"$ Ra_mm = {ra:.6f}",
        f"$ Rq_mm = {rq:.6f}",
        "$ Defect modeling guidance",
        f"$ {defect_note}",
        "$ This file is a keyword fragment / case package.",
        "$ Merge it into the main LS-DYNA mesh model before running the final impact simulation.",
        "*END",
    ]
    return "\n".join(lines)


def build_case_metadata(case_row: pd.Series, material_row: pd.Series) -> dict[str, object]:
    """Build metadata JSON content for one case package."""
    if bool(case_row["material_degradation"]):
        e_value = float(material_row["E"])
        sigma_y = float(material_row["sigma_y"])
        epsilon_f = float(material_row["epsilon_f"])
    else:
        e_value = float(material_row["E0"])
        sigma_y = float(material_row["sigma_y0"])
        epsilon_f = float(material_row["epsilon_f0"])

    metadata = {
        "case_id": str(case_row["case_id"]),
        "lambda_value": float(case_row["lambda_value"]),
        "impact_position": str(case_row["impact_position"]),
        "defect_type": str(case_row["defect_type"]),
        "material_degradation": bool(case_row["material_degradation"]),
        "geometric_defect": bool(case_row["geometric_defect"]),
        "D_AO": float(case_row["D_AO"]),
        "D_UV_E": float(case_row["D_UV_E"]),
        "D_UV_sigma": float(case_row["D_UV_sigma"]),
        "D_UV_epsilon": float(case_row["D_UV_epsilon"]),
        "D_AO_UV_E": float(case_row["D_AO_UV_E"]),
        "D_AO_UV_sigma": float(case_row["D_AO_UV_sigma"]),
        "D_AO_UV_epsilon": float(case_row["D_AO_UV_epsilon"]),
        "E_ratio": float(case_row["E_ratio"]),
        "sigma_y_ratio": float(case_row["sigma_y_ratio"]),
        "epsilon_f_ratio": float(case_row["epsilon_f_ratio"]),
        "E": e_value,
        "sigma_y": sigma_y,
        "epsilon_f": epsilon_f,
        "max_pit_depth": float(case_row["max_pit_depth"]),
        "equivalent_pit_radius": float(case_row["equivalent_pit_radius"]),
        "undercut_length": float(case_row["undercut_length"]),
        "roughness_Ra": float(case_row["roughness_Ra"]),
        "roughness_Rq": float(case_row["roughness_Rq"]),
    }
    return metadata


def build_case_readme(case_row: pd.Series) -> str:
    """Build human-readable README text for one case package."""
    case_id = str(case_row["case_id"])
    purpose = {
        "case_A_pristine": "Research purpose: establish the intact reference response without pre-damage.",
        "case_B_material_degraded": "Research purpose: isolate the effect of AO/UV-driven material parameter degradation.",
        "case_C_geometric_defect": "Research purpose: isolate the effect of AO-induced geometric defects under unchanged material properties.",
        "case_D_full_coupling": "Research purpose: evaluate the coupled influence of material degradation and geometric defects.",
    }[case_id]
    case_type = CASE_LABELS[case_id].replace("\n", " - ")

    compare_text = {
        "case_A_pristine": "Compare against B/C/D to quantify pre-damage effects relative to the intact baseline.",
        "case_B_material_degraded": "Compare against A to isolate material weakening, and against D to assess added geometric-defect sensitivity.",
        "case_C_geometric_defect": "Compare against A to isolate geometry-only influence, and against D to assess added material degradation.",
        "case_D_full_coupling": "Compare against A/B/C to evaluate the full coupled damage effect.",
    }[case_id]

    return "\n".join(
        [
            f"{purpose}",
            f"This package belongs to: {case_type}.",
            "LS-PrePost handling guidance:",
            f"- Impact position for this package: {case_row['impact_position']}.",
            f"- Defect type for this package: {case_row['defect_type']}.",
            "- Build the local defect geometry in LS-PrePost using the parameters in input.k and case_metadata.json.",
            "- Merge this keyword fragment into the main LS-DYNA mesh model before solution.",
            f"Case comparison guidance: {compare_text}",
            "Post-processing indicators to extract:",
            "- max_stress",
            "- max_plastic_strain",
            "- max_displacement",
            "- absorbed_energy",
            "- failed_elements",
            "- deleted_nodes",
            "- failure_flag",
        ]
    )


def plot_case_matrix_overview(case_matrix: pd.DataFrame, output_base: Path) -> None:
    """Plot a thesis-style matrix overview of the LS-DYNA case packages."""
    apply_publication_style()
    lambdas = sorted(case_matrix["lambda_value"].unique().tolist())
    cases = ["case_A_pristine", "case_B_material_degraded", "case_C_geometric_defect", "case_D_full_coupling"]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, len(cases))
    ax.set_ylim(0, len(lambdas))
    ax.axis("off")

    for row_idx, lambda_value in enumerate(reversed(lambdas)):
        y = row_idx
        for col_idx, case_id in enumerate(cases):
            rect = patches.Rectangle((col_idx, y), 1, 1, fill=False, linewidth=1.5, edgecolor="black")
            ax.add_patch(rect)
            label = CASE_LABELS[case_id]
            ax.text(col_idx + 0.5, y + 0.68, label, ha="center", va="center", fontsize=10, weight="bold")
            ax.text(col_idx + 0.5, y + 0.28, "center + offset", ha="center", va="center", fontsize=10)

    for i, case_id in enumerate(cases):
        ax.text(i + 0.5, len(lambdas) + 0.1, case_id.replace("case_", "").replace("_", " "), ha="center", va="bottom", fontsize=11, weight="bold")
    for i, lambda_value in enumerate(reversed(lambdas)):
        ax.text(-0.15, i + 0.5, f"lambda = {lambda_value}", ha="right", va="center", fontsize=11, weight="bold")

    ax.set_title("LS-DYNA case matrix overview")
    save_figure(fig, output_base)
    plt.close(fig)


def run_from_config(config_path: str | Path) -> dict[str, Path]:
    """Export all LS-DYNA case packages for the configured lambdas and impact positions."""
    config = load_yaml(config_path)
    output_root = ensure_dir(ROOT / config.get("output_dir", "outputs"))
    cases_root = ensure_dir(output_root / "lsdyna_cases")
    fig_dir = ensure_dir(output_root / "figures")

    case_matrix, material_cards, defect_params = ensure_lsdyna_outputs(config_path)

    index_rows: list[dict[str, object]] = []
    for _, case_row in case_matrix.iterrows():
        lambda_dir = ensure_dir(cases_root / f"lambda_{int(case_row['lambda_value'])}")
        impact_dir = ensure_dir(lambda_dir / str(case_row["impact_position"]))
        case_dir = ensure_dir(impact_dir / str(case_row["case_id"]))

        defect_type = str(case_row["defect_type"])
        defect_row = defect_params.loc[defect_params["defect_type"] == defect_type].iloc[0]
        material_row = material_cards.loc[material_cards["lambda_value"] == case_row["lambda_value"]].iloc[0]

        input_k_path = case_dir / "input.k"
        metadata_path = case_dir / "case_metadata.json"
        readme_path = case_dir / "README_case.txt"

        input_k_path.write_text(build_input_k(case_row, material_row, defect_row), encoding="utf-8")
        metadata = build_case_metadata(case_row, material_row)
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        readme_path.write_text(build_case_readme(case_row), encoding="utf-8")

        index_rows.append(
            {
                "package_path": portable_path(case_dir),
                "case_id": case_row["case_id"],
                "lambda_value": case_row["lambda_value"],
                "impact_position": case_row["impact_position"],
                "defect_type": case_row["defect_type"],
                "material_degradation": case_row["material_degradation"],
                "geometric_defect": case_row["geometric_defect"],
                "E_ratio": case_row["E_ratio"],
                "sigma_y_ratio": case_row["sigma_y_ratio"],
                "epsilon_f_ratio": case_row["epsilon_f_ratio"],
                "max_pit_depth": case_row["max_pit_depth"],
                "equivalent_pit_radius": case_row["equivalent_pit_radius"],
                "undercut_length": case_row["undercut_length"],
                "roughness_Ra": case_row["roughness_Ra"],
                "roughness_Rq": case_row["roughness_Rq"],
                "input_k_path": portable_path(input_k_path),
                "metadata_path": portable_path(metadata_path),
                "readme_path": portable_path(readme_path),
            }
        )

    index_path = save_dataframe(pd.DataFrame(index_rows), cases_root / "case_package_index.csv")
    plot_case_matrix_overview(case_matrix, fig_dir / "lsdyna_case_matrix_overview")

    return {
        "cases_root": cases_root,
        "index_csv": index_path,
        "overview_png": fig_dir / "lsdyna_case_matrix_overview.png",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "lsdyna_defect.yaml"))
    args = parser.parse_args()
    run_from_config(args.config)


if __name__ == "__main__":
    main()
