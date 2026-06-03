"""Run the full thesis-oriented workflow."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_script(script_name: str, config_name: str | None = None) -> None:
    command = [sys.executable, str(ROOT / "scripts" / script_name)]
    if config_name is not None:
        command.extend(["--config", str(ROOT / "config" / config_name)])
    subprocess.run(command, check=True)


def main() -> None:
    run_script("run_mc_2d.py", "mc_erosion_2d.yaml")
    run_script("run_mc_3d.py", "mc_erosion_3d.yaml")
    run_script("run_md_parameter_extraction.py", "md_tensile.yaml")
    run_script("generate_lsdyna_defect_cases.py", "lsdyna_defect.yaml")
    run_script("export_lsdyna_case_packages.py", "lsdyna_defect.yaml")


if __name__ == "__main__":
    main()
