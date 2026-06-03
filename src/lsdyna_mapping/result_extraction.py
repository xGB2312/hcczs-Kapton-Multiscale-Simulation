"""Utilities for extracting comparable metrics from LS-DYNA trial outputs.

The routines in this module are intentionally conservative. They only extract
metrics that can be read directly and reproducibly from the currently enabled
ASCII outputs (`messag`, `matsum`, `nodout`). Metrics that require extra
stress/element output databases are left blank and clearly flagged by the
caller.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d+|\d+\.|\.\d+|\d+)(?:[Ee][+-]?\d+)?")
FAIL_ELEMENT_RE = re.compile(r"solid element\s+(\d+)\s+failed at time\s+([0-9.E+-]+)", re.IGNORECASE)
DELETED_NODE_RES = [
    re.compile(r"deleted node[s]?\s*[:=]?\s*(\d+)", re.IGNORECASE),
    re.compile(r"node\s+(\d+)\s+deleted", re.IGNORECASE),
    re.compile(r"node\s+number\s+(\d+)\s+deleted", re.IGNORECASE),
]
DEV_STRAIN_RE = re.compile(
    r"deviatoric strain of element.*?\n\s*([0-9.E+-]+)\s+>\s+failure crit\s+([0-9.E+-]+)\s+at time\s+([0-9.E+-]+)",
    re.IGNORECASE | re.DOTALL,
)
TIME_RE = re.compile(r"^\s*time\s*=\s*([0-9.E+-]+)\s*$", re.IGNORECASE)
MAT_LINE_RE = re.compile(
    r"mat\.\#=\s*(\d+)\s+inten=\s*([0-9.E+-]+)\s+kinen=\s*([0-9.E+-]+)\s+eroded_ie=\s*([0-9.E+-]+)\s+eroded_ke=\s*([0-9.E+-]+)",
    re.IGNORECASE,
)


@dataclass
class CaseMetrics:
    """Extracted metrics for one LS-DYNA case directory."""

    case_id: str
    lambda_value: float
    impact_position: str
    defect_type: str
    material_degradation: bool
    geometric_defect: bool
    max_stress: float | None
    max_plastic_strain: float | None
    max_displacement: float | None
    absorbed_energy: float | None
    failed_elements: int
    deleted_nodes: int
    failure_flag: bool
    notes: str

    def to_row(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "lambda_value": self.lambda_value,
            "impact_position": self.impact_position,
            "defect_type": self.defect_type,
            "material_degradation": self.material_degradation,
            "geometric_defect": self.geometric_defect,
            "max_stress": self.max_stress,
            "max_plastic_strain": self.max_plastic_strain,
            "max_displacement": self.max_displacement,
            "absorbed_energy": self.absorbed_energy,
            "failed_elements": self.failed_elements,
            "deleted_nodes": self.deleted_nodes,
            "failure_flag": self.failure_flag,
            "notes": self.notes,
        }


def _safe_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_messag(path: Path) -> dict[str, object]:
    """Extract failure-related metrics from LS-DYNA `messag`.

    Returns failed element count, deleted node count, first failure time, and
    a plastic-strain proxy when warning lines are present.
    """

    text = path.read_text(encoding="utf-8", errors="ignore")
    failed_elements: set[int] = set()
    first_failure_time: float | None = None
    for match in FAIL_ELEMENT_RE.finditer(text):
        failed_elements.add(int(match.group(1)))
        failure_time = float(match.group(2))
        if first_failure_time is None or failure_time < first_failure_time:
            first_failure_time = failure_time

    deleted_nodes: set[int] = set()
    for pattern in DELETED_NODE_RES:
        for match in pattern.finditer(text):
            deleted_nodes.add(int(match.group(1)))

    plastic_values = [float(match.group(1)) for match in DEV_STRAIN_RE.finditer(text)]
    max_plastic_strain = max(plastic_values) if plastic_values else None

    return {
        "failed_elements": len(failed_elements),
        "deleted_nodes": len(deleted_nodes),
        "failure_flag": bool(failed_elements or deleted_nodes),
        "first_failure_time_ms": first_failure_time * 1.0e3 if first_failure_time is not None else None,
        "max_plastic_strain": max_plastic_strain,
    }


def parse_matsum(path: Path, target_mat_id: int = 1) -> dict[str, object]:
    """Extract plate absorbed-energy proxy from `matsum`.

    The current workflow uses `internal energy + eroded internal energy` of the
    Kapton plate material (`mat.#=1`) as a consistent absorbed-energy proxy.
    """

    current_time: float | None = None
    max_absorbed: float | None = None
    max_time: float | None = None

    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        time_match = TIME_RE.match(line)
        if time_match:
            current_time = float(time_match.group(1))
            continue
        mat_match = MAT_LINE_RE.search(line)
        if not mat_match:
            continue
        mat_id = int(mat_match.group(1))
        if mat_id != target_mat_id:
            continue
        internal_energy = float(mat_match.group(2))
        eroded_internal_energy = float(mat_match.group(4))
        absorbed = internal_energy + eroded_internal_energy
        if max_absorbed is None or absorbed > max_absorbed:
            max_absorbed = absorbed
            max_time = current_time

    return {
        "absorbed_energy": max_absorbed,
        "absorbed_energy_time_ms": max_time * 1.0e3 if max_time is not None else None,
    }


def parse_nodout(path: Path) -> dict[str, object]:
    """Extract maximum nodal displacement magnitude from `nodout`."""

    return parse_nodout_for_nodes(path, target_node_ids=None)


def parse_nodout_for_nodes(path: Path, target_node_ids: set[int] | None) -> dict[str, object]:
    """Extract maximum displacement magnitude, optionally filtering node IDs."""

    max_displacement: float | None = None
    max_node_id: int | None = None
    in_table = False

    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith("nodal point"):
            in_table = True
            continue
        if "n o d a l" in stripped.lower():
            in_table = False
            continue
        if not in_table:
            continue
        tokens = FLOAT_RE.findall(raw_line)
        if len(tokens) < 4:
            continue
        try:
            node_id = int(float(tokens[0]))
        except ValueError:
            continue
        if target_node_ids is not None and node_id not in target_node_ids:
            continue
        try:
            x_disp = float(tokens[1])
            y_disp = float(tokens[2])
            z_disp = float(tokens[3])
        except ValueError:
            continue
        disp = math.sqrt(x_disp * x_disp + y_disp * y_disp + z_disp * z_disp)
        if max_displacement is None or disp > max_displacement:
            max_displacement = disp
            max_node_id = node_id

    return {
        "max_displacement": max_displacement,
        "max_displacement_node_id": max_node_id,
    }


def parse_history_node_ids_from_input(path: Path) -> list[int]:
    """Read node IDs listed under `*DATABASE_HISTORY_NODE` from the input deck."""

    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for idx, raw_line in enumerate(lines):
        if raw_line.strip().upper() == "*DATABASE_HISTORY_NODE":
            if idx + 1 >= len(lines):
                return []
            node_line = lines[idx + 1]
            node_ids: list[int] = []
            for token in node_line.replace(",", " ").split():
                try:
                    node_ids.append(int(float(token)))
                except ValueError:
                    continue
            return node_ids
    return []


def parse_case_metadata(path: Path) -> dict[str, object]:
    """Read one case metadata JSON row using pandas for permissive typing."""

    return pd.read_json(path, typ="series").to_dict()


def extract_case_metrics(trial_case_dir: Path, package_case_dir: Path | None = None) -> CaseMetrics:
    """Extract all currently available metrics for one solved case directory."""

    metadata_path = trial_case_dir / "trial_case_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing trial metadata: {metadata_path}")
    meta = parse_case_metadata(metadata_path)

    package_meta = {}
    if package_case_dir is not None:
        package_meta_path = package_case_dir / "case_metadata.json"
        if package_meta_path.exists():
            package_meta = parse_case_metadata(package_meta_path)

    messag_metrics = parse_messag(trial_case_dir / "messag") if (trial_case_dir / "messag").exists() else {}
    matsum_metrics = parse_matsum(trial_case_dir / "matsum") if (trial_case_dir / "matsum").exists() else {}
    history_nodes = parse_history_node_ids_from_input(trial_case_dir / "input.k") if (trial_case_dir / "input.k").exists() else []
    kapton_monitor_nodes = {history_nodes[0]} if history_nodes else None
    nodout_metrics = (
        parse_nodout_for_nodes(trial_case_dir / "nodout", kapton_monitor_nodes)
        if (trial_case_dir / "nodout").exists()
        else {}
    )

    notes: list[str] = []
    if (trial_case_dir / "glstat").exists():
        notes.append("absorbed_energy uses MATSUM mat.#=1 internal+eroded internal energy proxy")
    if history_nodes:
        notes.append(f"max_displacement uses Kapton history node {history_nodes[0]}")
    else:
        notes.append("max_displacement uses all NODOUT nodes because no history node list was found")
    if messag_metrics.get("max_plastic_strain") is None:
        notes.append("max_plastic_strain unavailable from current messag output")
    else:
        notes.append("max_plastic_strain uses messag deviatoric-strain warning proxy")
    notes.append("max_stress unavailable without stress/element history database")
    if int(messag_metrics.get("deleted_nodes", 0)) == 0:
        notes.append("deleted_nodes=0 in current run outputs")

    return CaseMetrics(
        case_id=str(meta["case_id"]),
        lambda_value=float(meta["lambda_value"]),
        impact_position=str(meta["impact_position"]),
        defect_type=str(package_meta.get("defect_type", "unknown")),
        material_degradation=bool(package_meta.get("material_degradation", False)),
        geometric_defect=bool(package_meta.get("geometric_defect", False)),
        max_stress=None,
        max_plastic_strain=_safe_float(str(messag_metrics.get("max_plastic_strain", ""))) if messag_metrics.get("max_plastic_strain") is not None else None,
        max_displacement=_safe_float(str(nodout_metrics.get("max_displacement", ""))) if nodout_metrics.get("max_displacement") is not None else None,
        absorbed_energy=_safe_float(str(matsum_metrics.get("absorbed_energy", ""))) if matsum_metrics.get("absorbed_energy") is not None else None,
        failed_elements=int(messag_metrics.get("failed_elements", 0)),
        deleted_nodes=int(messag_metrics.get("deleted_nodes", 0)),
        failure_flag=bool(messag_metrics.get("failure_flag", False)),
        notes="; ".join(notes),
    )


def build_comparison_rows(group_df: pd.DataFrame) -> list[dict[str, object]]:
    """Create the five thesis-core comparison groups for one lambda/impact set."""

    group_name_map = {
        "A_vs_B_material_degradation": ("case_A_pristine", "case_B_material_degraded", "只看材料退化影响"),
        "A_vs_C_geometric_defect": ("case_A_pristine", "case_C_geometric_defect", "只看几何缺陷影响"),
        "B_vs_D_defect_added_to_degraded_material": ("case_B_material_degraded", "case_D_full_coupling", "在退化材料上叠加缺陷影响"),
        "C_vs_D_degradation_added_to_defective_geometry": ("case_C_geometric_defect", "case_D_full_coupling", "在缺陷模型上叠加材料退化影响"),
        "A_vs_D_full_coupling_effect": ("case_A_pristine", "case_D_full_coupling", "完整 AO/UV 预损伤影响"),
    }
    metrics = [
        "max_stress",
        "max_plastic_strain",
        "max_displacement",
        "absorbed_energy",
        "failed_elements",
        "deleted_nodes",
        "failure_flag",
    ]

    by_case = {row["case_id"]: row for _, row in group_df.iterrows()}
    rows: list[dict[str, object]] = []
    for comparison_group, (baseline_case, target_case, interpretation) in group_name_map.items():
        if baseline_case not in by_case or target_case not in by_case:
            continue
        baseline = by_case[baseline_case]
        target = by_case[target_case]
        for metric in metrics:
            baseline_value = baseline.get(metric)
            target_value = target.get(metric)
            relative_change = None
            if pd.notna(baseline_value) and pd.notna(target_value):
                if metric == "failure_flag":
                    relative_change = None
                elif float(baseline_value) != 0.0:
                    relative_change = (float(target_value) - float(baseline_value)) / float(baseline_value) * 100.0
            rows.append(
                {
                    "comparison_group": comparison_group,
                    "baseline_case": baseline_case,
                    "target_case": target_case,
                    "metric": metric,
                    "baseline_value": baseline_value,
                    "target_value": target_value,
                    "relative_change_percent": relative_change,
                    "interpretation": interpretation,
                }
            )
    return rows


def write_case_extraction_tables(
    metrics_df: pd.DataFrame,
    package_root: Path,
    trial_root: Path | None = None,
) -> None:
    """Write filled extraction templates back into each case package directory."""

    for _, row in metrics_df.iterrows():
        lam = int(float(row["lambda_value"]))
        impact = str(row["impact_position"])
        case_id = str(row["case_id"])
        one_row_df = pd.DataFrame([row])
        package_case_dir = package_root / f"lambda_{lam}" / impact / case_id
        if package_case_dir.exists():
            one_row_df.to_csv(package_case_dir / "post_run_extraction_template.csv", index=False, encoding="utf-8-sig")
        if trial_root is not None:
            trial_case_dir = trial_root / f"lambda_{lam}" / impact / case_id
            if trial_case_dir.exists():
                one_row_df.to_csv(trial_case_dir / "post_run_extraction_template.csv", index=False, encoding="utf-8-sig")

    for (lam, impact), group_df in metrics_df.groupby(["lambda_value", "impact_position"]):
        comparison_df = pd.DataFrame(build_comparison_rows(group_df.reset_index(drop=True)))
        for case_id in group_df["case_id"]:
            package_case_dir = package_root / f"lambda_{int(float(lam))}" / str(impact) / str(case_id)
            if package_case_dir.exists():
                comparison_df.to_csv(package_case_dir / "case_run_summary_template.csv", index=False, encoding="utf-8-sig")
            if trial_root is not None:
                trial_case_dir = trial_root / f"lambda_{int(float(lam))}" / str(impact) / str(case_id)
                if trial_case_dir.exists():
                    comparison_df.to_csv(trial_case_dir / "case_run_summary_template.csv", index=False, encoding="utf-8-sig")


def collect_case_dirs(trial_root: Path) -> Iterable[Path]:
    """Yield solved case directories under the batch trial root."""

    for path in trial_root.rglob("trial_case_metadata.json"):
        yield path.parent
