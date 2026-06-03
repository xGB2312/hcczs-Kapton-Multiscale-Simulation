#!/usr/bin/env python3
"""Expand LS-DYNA case packages into full trial models and run them."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOLVER = Path(r"E:\lsdyna\ls-dyna_smp_d_R16.1_180-gd50332dbe5_winx64_ifort190_sse2_studentversion.exe")
BASELINE_KEY = ROOT / "lsdyna_kapton_impact" / "kapton_impact_baseline.key"
THRESHOLD_ROOT = ROOT / "lsdyna_sci_lambda_threshold_replicates"
TRIAL_ROOT = ROOT / "space_environment_coupling" / "outputs" / "lsdyna_trial_runs" / "all_24_cases"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all LS-DYNA case packages as expanded trial models.")
    parser.add_argument(
        "--index",
        default=str(ROOT / "space_environment_coupling" / "outputs" / "lsdyna_cases" / "case_package_index.csv"),
        help="Path to case_package_index.csv",
    )
    parser.add_argument("--ncpu", type=int, default=2)
    parser.add_argument("--memory", default="300m")
    parser.add_argument("--force", action="store_true", help="Re-run cases even if a normal messag already exists.")
    return parser.parse_args()


def source_key_for_case(lambda_value: int | float, impact_position: str, case_id: str) -> Path:
    rep = 1 if impact_position == "center" else 2
    if case_id == "case_A_pristine":
        return BASELINE_KEY
    lam_text = str(int(float(lambda_value))).replace(".", "p")
    return THRESHOLD_ROOT / f"lambda_{lam_text}p0_rep{rep}.key"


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


def apply_offset_to_baseline(lines: list[str], shift_x: float = 0.035) -> list[str]:
    proj_ids = set(range(163, 171))
    inside_node = False
    result: list[str] = []
    for line in lines:
        stripped = line.strip()
        upper = stripped.upper()
        if upper == "*NODE":
            inside_node = True
            result.append(line)
            continue
        if inside_node and stripped.startswith("*"):
            inside_node = False
        if inside_node and stripped:
            parts = [p.strip() for p in line.split(",")]
            try:
                nid = int(parts[0])
            except Exception:
                result.append(line)
                continue
            if nid in proj_ids and len(parts) >= 4:
                x = float(parts[1]) + shift_x
                parts[1] = f"{x:.6f}"
                result.append(",".join(parts))
                continue
        result.append(line)
    return result


def apply_edge_notch(lines: list[str]) -> list[str]:
    nodes: dict[int, tuple[float, float, float]] = {}
    plate_elements_to_remove: set[int] = set()
    in_node = False
    in_elem = False
    elem_lines: list[str] = []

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
            elem_lines.append(line)

    for line in elem_lines:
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


def build_full_model(case_row: pd.Series) -> str:
    source_key = source_key_for_case(case_row["lambda_value"], case_row["impact_position"], case_row["case_id"])
    lines = source_key.read_text(encoding="ascii", errors="ignore").splitlines()

    if case_row["case_id"] == "case_A_pristine":
        if case_row["impact_position"] == "offset":
            lines = apply_offset_to_baseline(lines)
        return "\n".join(lines) + "\n"

    if case_row["case_id"] == "case_B_material_degraded":
        return "\n".join(lines) + "\n"

    if case_row["case_id"] == "case_C_geometric_defect":
        lines = patch_pristine_material(lines)
        lines = apply_edge_notch(lines)
        return "\n".join(lines) + "\n"

    if case_row["case_id"] == "case_D_full_coupling":
        lines = apply_edge_notch(lines)
        return "\n".join(lines) + "\n"

    raise ValueError(f"Unsupported case_id: {case_row['case_id']}")


def run_case(case_row: pd.Series, ncpu: int, memory: str, force: bool) -> dict[str, str]:
    lam = int(float(case_row["lambda_value"]))
    case_dir = TRIAL_ROOT / f"lambda_{lam}" / case_row["impact_position"] / case_row["case_id"]
    case_dir.mkdir(parents=True, exist_ok=True)
    input_k = case_dir / "input.k"
    messag = case_dir / "messag"

    if not force and messag.exists():
        text = messag.read_text(errors="ignore")
        if "N o r m a l    t e r m i n a t i o n" in text:
            return {
                "lambda_value": str(lam),
                "impact_position": str(case_row["impact_position"]),
                "case_id": str(case_row["case_id"]),
                "status": "skipped_existing_normal",
                "run_dir": str(case_dir),
                "input_k": str(input_k),
            }

    input_k.write_text(build_full_model(case_row), encoding="ascii")

    cmd = [str(SOLVER), "i=input.k", f"ncpu={ncpu}", f"memory={memory}"]
    result = subprocess.run(cmd, cwd=case_dir, capture_output=True, text=True)

    status = "solver_error"
    if messag.exists():
        text = messag.read_text(errors="ignore")
        if "N o r m a l    t e r m i n a t i o n" in text:
            status = "normal"
        elif "error" in text.lower():
            status = "check_messag"

    summary = {
        "lambda_value": str(lam),
        "impact_position": str(case_row["impact_position"]),
        "case_id": str(case_row["case_id"]),
        "status": status,
        "return_code": str(result.returncode),
        "run_dir": str(case_dir),
        "input_k": str(input_k),
        "has_d3plot": str((case_dir / "d3plot").exists()),
        "has_glstat": str((case_dir / "glstat").exists()),
        "has_matsum": str((case_dir / "matsum").exists()),
        "has_messag": str((case_dir / "messag").exists()),
    }
    (case_dir / "trial_case_metadata.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    args = parse_args()
    if not SOLVER.exists():
        raise FileNotFoundError(f"LS-DYNA solver not found: {SOLVER}")

    index_df = pd.read_csv(args.index)
    TRIAL_ROOT.mkdir(parents=True, exist_ok=True)

    rows = []
    for _, row in index_df.iterrows():
        rows.append(run_case(row, args.ncpu, args.memory, args.force))

    out_csv = TRIAL_ROOT / "all_24_cases_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(out_csv)


if __name__ == "__main__":
    main()
