"""Material degradation mapping from AO/UV damage to LS-DYNA parameters."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_DAMAGE_INPUTS = {
    "D_AO": 0.05502,
    "D_UV_E": 0.16,
    "D_UV_sigma": 0.23,
    "D_UV_epsilon": 0.24,
}


def validate_damage_value(name: str, value: float) -> float:
    """Ensure a damage variable lies in the range [0, 1)."""
    if not (0.0 <= value < 1.0):
        raise ValueError(f"{name} must satisfy 0 <= D < 1, got {value}.")
    return value


def compute_damage_components(D_AO: float, D_UV_E: float, D_UV_sigma: float, D_UV_epsilon: float, lambda_value: float) -> dict[str, float]:
    """Compute coupled AO/UV damage using the thesis formulas."""
    D_AO = validate_damage_value("D_AO", D_AO)
    D_UV_E = validate_damage_value("D_UV_E", D_UV_E)
    D_UV_sigma = validate_damage_value("D_UV_sigma", D_UV_sigma)
    D_UV_epsilon = validate_damage_value("D_UV_epsilon", D_UV_epsilon)

    D_AO_UV_E = validate_damage_value("D_AO_UV_E", D_AO + D_UV_E + lambda_value * D_AO * D_UV_E)
    D_AO_UV_sigma = validate_damage_value("D_AO_UV_sigma", D_AO + D_UV_sigma + lambda_value * D_AO * D_UV_sigma)
    D_AO_UV_epsilon = validate_damage_value("D_AO_UV_epsilon", D_AO + D_UV_epsilon + lambda_value * D_AO * D_UV_epsilon)

    return {
        "D_AO": D_AO,
        "D_UV_E": D_UV_E,
        "D_UV_sigma": D_UV_sigma,
        "D_UV_epsilon": D_UV_epsilon,
        "D_AO_UV_E": D_AO_UV_E,
        "D_AO_UV_sigma": D_AO_UV_sigma,
        "D_AO_UV_epsilon": D_AO_UV_epsilon,
    }


def infer_damage_inputs_from_md(md_degradation_df: pd.DataFrame | None) -> dict[str, float]:
    """Infer default AO and UV degradation factors from MD outputs if available."""
    if md_degradation_df is None or md_degradation_df.empty:
        return DEFAULT_DAMAGE_INPUTS.copy()

    df = md_degradation_df.copy()
    key_col = "sample_id" if "sample_id" in df.columns else "label"

    if "ao_damaged" not in df[key_col].str.lower().tolist() or "ao_uv_damaged" not in df[key_col].str.lower().tolist():
        return DEFAULT_DAMAGE_INPUTS.copy()

    def pick(sample_name: str) -> pd.Series:
        mask = df[key_col].str.lower() == sample_name.lower()
        return df.loc[mask].iloc[0]

    ao = pick("ao_damaged")
    aouv = pick("ao_uv_damaged")

    D_AO = float(ao.get("D_sigma_y", ao.get("D_sigma", DEFAULT_DAMAGE_INPUTS["D_AO"])))
    D_UV_E = max(0.0, float(aouv.get("D_E", DEFAULT_DAMAGE_INPUTS["D_UV_E"])) - float(ao.get("D_E", 0.0)))
    D_UV_sigma = max(0.0, float(aouv.get("D_sigma_y", DEFAULT_DAMAGE_INPUTS["D_UV_sigma"])) - float(ao.get("D_sigma_y", 0.0)))
    D_UV_epsilon = max(0.0, float(aouv.get("D_epsilon_f", DEFAULT_DAMAGE_INPUTS["D_UV_epsilon"])) - float(ao.get("D_epsilon_f", 0.0)))

    try:
        return {
            "D_AO": validate_damage_value("D_AO", D_AO),
            "D_UV_E": validate_damage_value("D_UV_E", D_UV_E),
            "D_UV_sigma": validate_damage_value("D_UV_sigma", D_UV_sigma),
            "D_UV_epsilon": validate_damage_value("D_UV_epsilon", D_UV_epsilon),
        }
    except ValueError:
        warnings.warn("MD-derived damage factors exceeded expected bounds; falling back to default AO/UV values.")
        return DEFAULT_DAMAGE_INPUTS.copy()


def load_md_material_context(parameters_csv: str | Path, degradation_csv: str | Path) -> tuple[dict[str, float], pd.DataFrame]:
    """Load pristine material values and degradation factors if available."""
    param_path = Path(parameters_csv)
    deg_path = Path(degradation_csv)
    if not param_path.exists() or not deg_path.exists():
        warnings.warn("MD parameter tables are missing; LS-DYNA mapping will fall back to configured default AO/UV damage factors.")
        return {}, pd.DataFrame()

    params = pd.read_csv(param_path)
    degradation = pd.read_csv(deg_path)
    if params.empty or "sample_id" not in params.columns:
        warnings.warn("MD parameter table is missing the expected 'sample_id' column; falling back to default material context.")
        return {}, pd.DataFrame()

    pristine = params.loc[params["sample_id"].str.lower() == "pristine"].iloc[0]
    pristine_props = {
        "E0": float(pristine["E"]),
        "sigma_y0": float(pristine["sigma_y"]),
        "epsilon_f0": float(pristine["epsilon_f"]),
    }
    return pristine_props, degradation


def build_case_matrix(
    lambda_values: list[float],
    impact_positions: list[str],
    representative_defect_type: str,
    defect_row: pd.Series,
    damage_inputs: dict[str, float],
    pristine_props: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the final LS-DYNA case matrix and material card summary."""
    pristine_props = pristine_props or {"E0": 2500.0, "sigma_y0": 70.0, "epsilon_f0": 0.12}
    case_defs = [
        ("case_A_pristine", False, False),
        ("case_B_material_degraded", True, False),
        ("case_C_geometric_defect", False, True),
        ("case_D_full_coupling", True, True),
    ]

    case_rows: list[dict[str, float | str | bool]] = []
    material_rows: list[dict[str, float | str]] = []

    for lambda_value in lambda_values:
        damage = compute_damage_components(
            damage_inputs["D_AO"],
            damage_inputs["D_UV_E"],
            damage_inputs["D_UV_sigma"],
            damage_inputs["D_UV_epsilon"],
            lambda_value=lambda_value,
        )

        for impact_position in impact_positions:
            for case_id, material_deg, geom_deg in case_defs:
                E_ratio = 1.0 - damage["D_AO_UV_E"] if material_deg else 1.0
                sigma_ratio = 1.0 - damage["D_AO_UV_sigma"] if material_deg else 1.0
                epsilon_ratio = 1.0 - damage["D_AO_UV_epsilon"] if material_deg else 1.0

                case_rows.append(
                    {
                        "case_id": case_id,
                        "lambda_value": lambda_value,
                        "impact_position": impact_position,
                        "defect_type": representative_defect_type if geom_deg else "pristine_surface",
                        "material_degradation": material_deg,
                        "geometric_defect": geom_deg,
                        "D_AO": damage["D_AO"],
                        "D_UV_E": damage["D_UV_E"],
                        "D_UV_sigma": damage["D_UV_sigma"],
                        "D_UV_epsilon": damage["D_UV_epsilon"],
                        "D_AO_UV_E": damage["D_AO_UV_E"] if material_deg else 0.0,
                        "D_AO_UV_sigma": damage["D_AO_UV_sigma"] if material_deg else 0.0,
                        "D_AO_UV_epsilon": damage["D_AO_UV_epsilon"] if material_deg else 0.0,
                        "E_ratio": E_ratio,
                        "sigma_y_ratio": sigma_ratio,
                        "epsilon_f_ratio": epsilon_ratio,
                        "max_pit_depth": float(defect_row["max_pit_depth"]) if geom_deg else 0.0,
                        "equivalent_pit_radius": float(defect_row["equivalent_pit_radius"]) if geom_deg else 0.0,
                        "undercut_length": float(defect_row["undercut_length"]) if geom_deg else 0.0,
                        "roughness_Ra": float(defect_row["roughness_Ra"]) if geom_deg else 0.0,
                        "roughness_Rq": float(defect_row["roughness_Rq"]) if geom_deg else 0.0,
                    }
                )

        material_rows.append(
            {
                "lambda_value": lambda_value,
                "D_AO": damage["D_AO"],
                "D_UV_E": damage["D_UV_E"],
                "D_UV_sigma": damage["D_UV_sigma"],
                "D_UV_epsilon": damage["D_UV_epsilon"],
                "D_AO_UV_E": damage["D_AO_UV_E"],
                "D_AO_UV_sigma": damage["D_AO_UV_sigma"],
                "D_AO_UV_epsilon": damage["D_AO_UV_epsilon"],
                "E0": pristine_props["E0"],
                "sigma_y0": pristine_props["sigma_y0"],
                "epsilon_f0": pristine_props["epsilon_f0"],
                "E": pristine_props["E0"] * (1.0 - damage["D_AO_UV_E"]),
                "sigma_y": pristine_props["sigma_y0"] * (1.0 - damage["D_AO_UV_sigma"]),
                "epsilon_f": pristine_props["epsilon_f0"] * (1.0 - damage["D_AO_UV_epsilon"]),
            }
        )

    return pd.DataFrame(case_rows), pd.DataFrame(material_rows)
