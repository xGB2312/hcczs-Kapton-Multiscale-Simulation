"""Writers for LS-DYNA keyword snippet files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from common.io_utils import ensure_dir


def write_case_keyword_files(
    case_matrix: pd.DataFrame,
    material_cards: pd.DataFrame,
    defect_params: pd.Series,
    output_dir: str | Path,
    density: float,
    poisson: float,
) -> list[Path]:
    """Write one LS-DYNA keyword snippet for each A/B/C/D case."""
    out_dir = ensure_dir(output_dir)
    written: list[Path] = []

    for idx, case_id in enumerate(
        ["case_A_pristine", "case_B_material_degraded", "case_C_geometric_defect", "case_D_full_coupling"],
        start=1,
    ):
        subset = case_matrix.loc[case_matrix["case_id"] == case_id]
        first_row = subset.iloc[0]
        material_row = material_cards.iloc[-1] if case_id in {"case_B_material_degraded", "case_D_full_coupling"} else material_cards.iloc[0]
        etan = max(0.01 * float(material_row["E"]), 1e-6)

        lines = [
            "*KEYWORD",
            f"$ {case_id}",
            f"$ Supported lambda_values = {sorted(case_matrix['lambda_value'].unique().tolist())}",
            f"$ Supported impact_positions = {sorted(case_matrix['impact_position'].unique().tolist())}",
            f"$ representative_defect_type = {defect_params['defect_type']}",
            "*MAT_PIECEWISE_LINEAR_PLASTICITY",
            "$ MID, RO, E, PR, SIGY, ETAN, FAIL",
            f"{1000 + idx}, {density:.6e}, {float(material_row['E']):.6f}, {poisson:.6f}, {float(material_row['sigma_y']):.6f}, {etan:.6f}, {float(material_row['epsilon_f']):.6f}",
            "$ Defect case parameters",
            f"$ material_degradation = {bool(first_row['material_degradation'])}",
            f"$ geometric_defect = {bool(first_row['geometric_defect'])}",
            f"$ h_max_mm = {float(defect_params['h_max_mm']) if bool(first_row['geometric_defect']) else 0.0:.6f}",
            f"$ r_eq_mm = {float(defect_params['r_eq_mm']) if bool(first_row['geometric_defect']) else 0.0:.6f}",
            f"$ undercut_length_mm = {float(defect_params['undercut_length_mm']) if bool(first_row['geometric_defect']) else 0.0:.6f}",
            f"$ Ra_mm = {float(defect_params['Ra_mm']) if bool(first_row['geometric_defect']) else 0.0:.6f}",
            "$ Node/element definitions are not emitted here.",
            "$ Copy these parameters into the target LS-DYNA model for geometry construction.",
            "*END",
        ]

        path = out_dir / f"{case_id}.k"
        path.write_text("\n".join(lines), encoding="utf-8")
        written.append(path)
    return written
