#!/usr/bin/env python3
"""Run a small set of strengthened geometric-defect LS-DYNA cases.

This script keeps the same physical scope as the existing project, but moves
the equivalent defect closer to the actual impact-danger region so the
geometric-defect contribution can be assessed more clearly.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOLVER = Path(r"E:\lsdyna\ls-dyna_smp_d_R16.1_180-gd50332dbe5_winx64_ifort190_sse2_studentversion.exe")
THRESHOLD_ROOT = ROOT / "lsdyna_sci_lambda_threshold_replicates"
TRIAL_ROOT = ROOT / "space_environment_coupling" / "outputs" / "lsdyna_trial_runs" / "strengthened_defect_cases"


@dataclass
class StrengthenedCase:
    lambda_value: int
    impact_position: str
    case_id: str
    source_key: Path
    pristine_material: bool


STRENGTHENED_CASES = [
    StrengthenedCase(
        lambda_value=4,
        impact_position="offset",
        case_id="case_C_geometric_defect",
        source_key=THRESHOLD_ROOT / "lambda_4p0_rep2.key",
        pristine_material=True,
    ),
    StrengthenedCase(
        lambda_value=4,
        impact_position="offset",
        case_id="case_D_full_coupling",
        source_key=THRESHOLD_ROOT / "lambda_4p0_rep2.key",
        pristine_material=False,
    ),
    StrengthenedCase(
        lambda_value=7,
        impact_position="offset",
        case_id="case_C_geometric_defect",
        source_key=THRESHOLD_ROOT / "lambda_7p0_rep2.key",
        pristine_material=True,
    ),
    StrengthenedCase(
        lambda_value=7,
        impact_position="offset",
        case_id="case_D_full_coupling",
        source_key=THRESHOLD_ROOT / "lambda_7p0_rep2.key",
        pristine_material=False,
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run strengthened local-defect LS-DYNA cases.")
    parser.add_argument("--ncpu", type=int, default=2)
    parser.add_argument("--memory", default="300m")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def patch_pristine_material(lines: list[str]) -> list[str]:
    result: list[str] = []
    mat024_count = 0
    erosion_pending = False
    for line in lines:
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


def apply_strengthened_local_defect(lines: list[str], impact_position: str) -> tuple[list[str], list[int]]:
    """Delete a compact set of top-layer plate elements near the impact zone."""

    nodes: dict[int, tuple[float, float, float]] = {}
    plate_elements: list[tuple[int, int, list[int], float, float, float]] = []
    in_node = False
    in_elem = False

    for line in lines:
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
            cz = sum(p[2] for p in xyz) / 8.0
            plate_elements.append((eid, pid, nids, cx, cy, cz))

    if impact_position == "offset":
        def select_region(cx: float, cy: float, cz: float) -> bool:
            # Strengthen the notch near the dangerous zone without deleting the
            # direct center-contact patch, so contact is preserved but the
            # nearby support region is weakened.
            return 0.25 <= cx <= 0.55 and abs(cy) <= 0.25 and cz >= 0.09
    else:
        def select_region(cx: float, cy: float, cz: float) -> bool:
            return abs(cx) <= 0.5 and abs(cy) <= 0.3 and cz >= 0.09

    removed_eids = [eid for eid, _, _, cx, cy, cz in plate_elements if select_region(cx, cy, cz)]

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
            if eid in removed_eids:
                continue
        output.append(line)
    return output, removed_eids


def build_model_text(case: StrengthenedCase) -> tuple[str, list[int]]:
    lines = case.source_key.read_text(encoding="ascii", errors="ignore").splitlines()
    if case.pristine_material:
        lines = patch_pristine_material(lines)
    lines, removed_eids = apply_strengthened_local_defect(lines, case.impact_position)
    return "\n".join(lines) + "\n", removed_eids


def run_case(case: StrengthenedCase, ncpu: int, memory: str, force: bool) -> dict[str, object]:
    run_dir = TRIAL_ROOT / f"lambda_{case.lambda_value}" / case.impact_position / case.case_id
    run_dir.mkdir(parents=True, exist_ok=True)
    input_k = run_dir / "input.k"
    messag = run_dir / "messag"

    if not force and messag.exists():
        text = messag.read_text(errors="ignore")
        if "N o r m a l    t e r m i n a t i o n" in text:
            metadata_path = run_dir / "trial_case_metadata.json"
            if metadata_path.exists():
                return json.loads(metadata_path.read_text(encoding="utf-8"))

    model_text, removed_eids = build_model_text(case)
    input_k.write_text(model_text, encoding="ascii")

    cmd = [str(SOLVER), "i=input.k", f"ncpu={ncpu}", f"memory={memory}"]
    result = subprocess.run(cmd, cwd=run_dir, capture_output=True, text=True)

    status = "solver_error"
    if messag.exists():
        text = messag.read_text(errors="ignore")
        if "N o r m a l    t e r m i n a t i o n" in text:
            status = "normal"
        elif "error" in text.lower():
            status = "check_messag"

    metadata = {
        "lambda_value": case.lambda_value,
        "impact_position": case.impact_position,
        "case_id": case.case_id,
        "status": status,
        "return_code": result.returncode,
        "run_dir": str(run_dir),
        "input_k": str(input_k),
        "has_d3plot": (run_dir / "d3plot").exists(),
        "has_glstat": (run_dir / "glstat").exists(),
        "has_matsum": (run_dir / "matsum").exists(),
        "has_messag": messag.exists(),
        "strengthened_defect": True,
        "removed_plate_element_ids": removed_eids,
        "removed_plate_element_count": len(removed_eids),
    }
    (run_dir / "trial_case_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def main() -> None:
    args = parse_args()
    if not SOLVER.exists():
        raise FileNotFoundError(f"LS-DYNA solver not found: {SOLVER}")
    TRIAL_ROOT.mkdir(parents=True, exist_ok=True)

    rows = [run_case(case, args.ncpu, args.memory, args.force) for case in STRENGTHENED_CASES]
    out_csv = TRIAL_ROOT / "strengthened_defect_cases_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(out_csv)


if __name__ == "__main__":
    main()
