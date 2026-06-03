#!/usr/bin/env python3
"""Build and run the remaining four LS-DYNA minimal validation cases."""

from __future__ import annotations

import argparse
import csv
import subprocess
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOLVER = Path(r"E:\lsdyna\ls-dyna_smp_d_R16.1_180-gd50332dbe5_winx64_ifort190_sse2_studentversion.exe")
TRIAL_ROOT = ROOT / "space_environment_coupling" / "outputs" / "lsdyna_trial_runs"


@dataclass
class TrialCase:
    name: str
    source_key: Path
    description: str
    pristine_material: bool = False
    edge_notch: bool = False


TRIAL_CASES = [
    TrialCase(
        name="case_B_material_degraded_offset_lambda7",
        source_key=ROOT / "lsdyna_sci_lambda_threshold_replicates" / "lambda_7p0_rep2.key",
        description="Offset impact, material degradation only, no geometric defect.",
    ),
    TrialCase(
        name="case_C_geometric_defect_offset_lambda0",
        source_key=ROOT / "lsdyna_sci_lambda_threshold_replicates" / "lambda_0p0_rep2.key",
        description="Offset impact, pristine material restored, edge-notch geometric defect only.",
        pristine_material=True,
        edge_notch=True,
    ),
    TrialCase(
        name="case_D_full_coupling_offset_lambda7",
        source_key=ROOT / "lsdyna_sci_lambda_threshold_replicates" / "lambda_7p0_rep2.key",
        description="Offset impact, degraded material plus edge-notch geometric defect.",
        edge_notch=True,
    ),
    TrialCase(
        name="case_D_full_coupling_center_lambda7",
        source_key=ROOT / "lsdyna_sci_lambda_threshold_replicates" / "lambda_7p0_rep1.key",
        description="Center impact, degraded material plus edge-notch geometric defect.",
        edge_notch=True,
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the remaining four LS-DYNA validation cases.")
    parser.add_argument("--ncpu", type=int, default=2)
    parser.add_argument("--memory", default="300m")
    return parser.parse_args()


def modify_key_text(text: str, pristine_material: bool, edge_notch: bool) -> str:
    lines = text.splitlines()
    if pristine_material:
        lines = patch_pristine_material(lines)
    if edge_notch:
        lines = apply_edge_notch(lines)
    return "\n".join(lines) + "\n"


def patch_pristine_material(lines: list[str]) -> list[str]:
    result: list[str] = []
    mat024_count = 0
    erosion_pending = False
    for i, line in enumerate(lines):
        stripped = line.strip().upper()
        result.append(line)
        if stripped == "*MAT_PIECEWISE_LINEAR_PLASTICITY":
            mat024_count += 1
            continue
        if mat024_count == 1 and len(result) >= 2 and result[-2].strip().upper() == "*MAT_PIECEWISE_LINEAR_PLASTICITY":
            result[-1] = "1,1.42e-6,2.50000,0.34,0.23100,0.03000,0.08000,0.0"
        elif stripped == "*MAT_ADD_EROSION":
            erosion_pending = True
        elif erosion_pending and len(result) >= 2 and result[-2].strip().upper() == "*MAT_ADD_EROSION":
            result[-1] = "1,0,0.0,0.0,0.08000,0.0,1,1"
            erosion_pending = False
        elif len(result) >= 2 and result[-2].startswith("1,0,0.0,0.0,0.08000") and result[-1].count(",") >= 7:
            result[-1] = "0.0,0.0,0.0,0.12000,0.0,0.0,0.0,0.0"
    return result


def apply_edge_notch(lines: list[str]) -> list[str]:
    nodes: dict[int, tuple[float, float, float]] = {}
    plate_elements_to_remove: set[int] = set()
    in_node = False
    in_elem = False
    elem_lines: list[tuple[int, str]] = []

    for idx, line in enumerate(lines):
        stripped = line.strip()
        upper = stripped.upper()
        if upper == "*NODE":
            in_node = True
            in_elem = False
            continue
        if upper == "*ELEMENT_SOLID":
            in_node = False
            in_elem = True
            continue
        if stripped.startswith("*"):
            in_node = False
            in_elem = False
        if in_node and stripped:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                try:
                    nid = int(parts[0])
                    nodes[nid] = (float(parts[1]), float(parts[2]), float(parts[3]))
                except ValueError:
                    pass
        elif in_elem and stripped:
            elem_lines.append((idx, line))

    # Build a simple edge-notch by deleting plate elements near the +x edge and |y| <= 0.2.
    for idx, line in elem_lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 10:
            continue
        try:
            eid = int(parts[0])
            pid = int(parts[1])
            nids = [int(p) for p in parts[2:10]]
        except ValueError:
            continue
        if pid != 1:
            continue
        xyz = [nodes[nid] for nid in nids if nid in nodes]
        if len(xyz) != 8:
            continue
        cx = sum(p[0] for p in xyz) / 8.0
        cy = sum(p[1] for p in xyz) / 8.0
        if cx >= 1.7 and abs(cy) <= 0.2:
            plate_elements_to_remove.add(eid)

    output: list[str] = []
    in_elem = False
    for line in lines:
        stripped = line.strip()
        upper = stripped.upper()
        if upper == "*ELEMENT_SOLID":
            in_elem = True
            output.append(line)
            continue
        if stripped.startswith("*") and upper != "*ELEMENT_SOLID":
            in_elem = False
        if in_elem and stripped:
            parts = [p.strip() for p in line.split(",")]
            try:
                eid = int(parts[0])
            except (ValueError, IndexError):
                output.append(line)
                continue
            if eid in plate_elements_to_remove:
                continue
        output.append(line)
    return output


def run_case(case: TrialCase, ncpu: int, memory: str) -> dict[str, str]:
    run_dir = TRIAL_ROOT / case.name
    run_dir.mkdir(parents=True, exist_ok=True)
    input_k = run_dir / "input.k"
    source_text = case.source_key.read_text(encoding="ascii", errors="ignore")
    input_k.write_text(modify_key_text(source_text, case.pristine_material, case.edge_notch), encoding="ascii")

    cmd = [str(SOLVER), "i=input.k", f"ncpu={ncpu}", f"memory={memory}"]
    result = subprocess.run(cmd, cwd=run_dir, capture_output=True, text=True)

    messag = run_dir / "messag"
    status = "solver_error"
    if messag.exists():
        text = messag.read_text(errors="ignore")
        if "N o r m a l    t e r m i n a t i o n" in text:
            status = "normal"
        elif "error" in text.lower():
            status = "check_messag"

    summary_path = run_dir / "run_check_summary.md"
    summary_path.write_text(build_summary(case, run_dir, result.returncode, status), encoding="utf-8")

    return {
        "case_name": case.name,
        "source_key": str(case.source_key),
        "status": status,
        "return_code": str(result.returncode),
        "run_dir": str(run_dir),
        "has_d3plot": str((run_dir / "d3plot").exists()),
        "has_glstat": str((run_dir / "glstat").exists()),
        "has_matsum": str((run_dir / "matsum").exists()),
        "has_messag": str((run_dir / "messag").exists()),
    }


def build_summary(case: TrialCase, run_dir: Path, return_code: int, status: str) -> str:
    return "\n".join(
        [
            f"# {case.name}",
            "",
            f"- Source key: `{case.source_key}`",
            f"- Trial run directory: `{run_dir}`",
            f"- Description: {case.description}",
            f"- Return code: `{return_code}`",
            f"- Status: `{status}`",
            f"- d3plot exists: `{(run_dir / 'd3plot').exists()}`",
            f"- glstat exists: `{(run_dir / 'glstat').exists()}`",
            f"- matsum exists: `{(run_dir / 'matsum').exists()}`",
            f"- messag exists: `{(run_dir / 'messag').exists()}`",
            "",
            "## Modeling Assumptions",
            "",
            "- Geometric-defect trial cases use a simple edge-element removal near the +x boundary to represent an edge-notch-like weakening zone.",
            "- This is a trial-run approximation intended to verify the solve chain before any finer mesh-level defect reconstruction.",
        ]
    ) + "\n"


def write_overall_csv(rows: list[dict[str, str]]) -> Path:
    out_csv = TRIAL_ROOT / "remaining_validation_runs_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out_csv


def main() -> None:
    args = parse_args()
    if not SOLVER.exists():
        raise FileNotFoundError(f"LS-DYNA solver not found: {SOLVER}")
    TRIAL_ROOT.mkdir(parents=True, exist_ok=True)
    rows = [run_case(case, args.ncpu, args.memory) for case in TRIAL_CASES]
    out_csv = write_overall_csv(rows)
    print(out_csv)


if __name__ == "__main__":
    main()
