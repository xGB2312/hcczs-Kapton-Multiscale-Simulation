import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from md_tensile.extract_parameters import batch_extract_parameters
from md_tensile.parse_lammps import generate_synthetic_lammps_case, load_tensile_dataframe


class TestMDTensile(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="md_tensile_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _write_sample(self, folder: Path, name: str, cfg: dict) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "stress_strain.txt"
        df = generate_synthetic_lammps_case(cfg)
        df.to_csv(path, sep=" ", index=False)
        return path

    def test_curve_reading_success(self):
        path = self._write_sample(
            self.tmp_dir / "pristine",
            "pristine",
            {
                "n_points": 60,
                "max_strain": 0.1,
                "modulus_gpa": 2.3,
                "yield_strain": 0.02,
                "peak_strain": 0.06,
                "peak_stress_mpa": 120.0,
                "failure_strain": 0.09,
            },
        )
        loaded = load_tensile_dataframe(path, stress_column="stress_xx")
        self.assertIn("stress_xx", loaded.columns)
        self.assertGreater(len(loaded), 10)

    def test_extracted_parameters_positive(self):
        pristine = self._write_sample(
            self.tmp_dir / "data" / "md_tensile" / "pristine",
            "pristine",
            {
                "n_points": 120,
                "max_strain": 0.16,
                "modulus_gpa": 2.5,
                "yield_strain": 0.03,
                "peak_strain": 0.10,
                "peak_stress_mpa": 145.0,
                "failure_strain": 0.14,
            },
        )
        ao = self._write_sample(
            self.tmp_dir / "data" / "md_tensile" / "ao_damaged",
            "ao_damaged",
            {
                "n_points": 120,
                "max_strain": 0.16,
                "modulus_gpa": 2.1,
                "yield_strain": 0.028,
                "peak_strain": 0.09,
                "peak_stress_mpa": 125.0,
                "failure_strain": 0.12,
            },
        )
        aouv = self._write_sample(
            self.tmp_dir / "data" / "md_tensile" / "ao_uv_damaged",
            "ao_uv_damaged",
            {
                "n_points": 120,
                "max_strain": 0.16,
                "modulus_gpa": 1.8,
                "yield_strain": 0.024,
                "peak_strain": 0.075,
                "peak_stress_mpa": 105.0,
                "failure_strain": 0.10,
            },
        )

        config = {
            "samples": {
                "pristine": {"path": str(pristine), "label": "Pristine Kapton"},
                "ao_damaged": {"path": str(ao), "label": "AO-damaged Kapton"},
                "ao_uv_damaged": {"path": str(aouv), "label": "AO/UV-equivalent damaged Kapton"},
            },
            "columns": {
                "step": "step",
                "strain": "strain",
                "stress": "stress_xx",
                "temperature": "temperature",
                "potential_energy": "potential_energy",
            },
            "units": {"stress": "GPa", "strain": "dimensionless"},
            "elastic_fit_range": {"min": 0.0, "max": 0.03},
            "yield_offset": {"enabled": True, "offset_strain": 0.002},
            "smoothing": {"enabled": True, "window": 21, "polyorder": 3},
            "failure_drop_fraction": 0.80,
        }
        param_df, degradation_df, _, _ = batch_extract_parameters(config)
        self.assertTrue((param_df["E"] > 0).all())
        self.assertTrue((param_df["sigma_y"] > 0).all())
        self.assertTrue((param_df["epsilon_f"] > 0).all())
        damaged = degradation_df.loc[degradation_df["sample_id"] != "pristine"]
        self.assertTrue(((damaged[["D_E", "D_sigma_y", "D_epsilon_f"]] >= 0) & (damaged[["D_E", "D_sigma_y", "D_epsilon_f"]] <= 1)).all().all())

    def test_script_outputs_exist(self):
        pristine = self._write_sample(
            self.tmp_dir / "inputs" / "pristine",
            "pristine",
            {
                "n_points": 100,
                "max_strain": 0.15,
                "modulus_gpa": 2.4,
                "yield_strain": 0.03,
                "peak_strain": 0.10,
                "peak_stress_mpa": 140.0,
                "failure_strain": 0.13,
            },
        )
        ao = self._write_sample(
            self.tmp_dir / "inputs" / "ao_damaged",
            "ao_damaged",
            {
                "n_points": 100,
                "max_strain": 0.15,
                "modulus_gpa": 2.0,
                "yield_strain": 0.028,
                "peak_strain": 0.09,
                "peak_stress_mpa": 120.0,
                "failure_strain": 0.11,
            },
        )
        aouv = self._write_sample(
            self.tmp_dir / "inputs" / "ao_uv_damaged",
            "ao_uv_damaged",
            {
                "n_points": 100,
                "max_strain": 0.15,
                "modulus_gpa": 1.8,
                "yield_strain": 0.024,
                "peak_strain": 0.075,
                "peak_stress_mpa": 100.0,
                "failure_strain": 0.095,
            },
        )
        config = {
            "samples": {
                "pristine": {"path": str(pristine), "label": "Pristine Kapton"},
                "ao_damaged": {"path": str(ao), "label": "AO-damaged Kapton"},
                "ao_uv_damaged": {"path": str(aouv), "label": "AO/UV-equivalent damaged Kapton"},
            },
            "columns": {
                "step": "step",
                "strain": "strain",
                "stress": "stress_xx",
                "temperature": "temperature",
                "potential_energy": "potential_energy",
            },
            "units": {"stress": "GPa", "strain": "dimensionless"},
            "elastic_fit_range": {"min": 0.0, "max": 0.03},
            "yield_offset": {"enabled": True, "offset_strain": 0.002},
            "smoothing": {"enabled": True, "window": 21, "polyorder": 3},
            "failure_drop_fraction": 0.80,
            "output": {
                "figures_dir": str(self.tmp_dir / "outputs" / "figures"),
                "tables_dir": str(self.tmp_dir / "outputs" / "tables"),
                "data_dir": str(self.tmp_dir / "outputs" / "data"),
            },
        }
        cfg = self.tmp_dir / "md.yaml"
        cfg.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_md_parameter_extraction.py"), "--config", str(cfg)], check=True)

        self.assertTrue((self.tmp_dir / "outputs" / "tables" / "md_extracted_parameters.csv").exists())
        self.assertTrue((self.tmp_dir / "outputs" / "tables" / "md_degradation_factors.csv").exists())
        self.assertTrue((self.tmp_dir / "outputs" / "figures" / "md_stress_strain_comparison.png").exists())
        self.assertTrue((self.tmp_dir / "outputs" / "figures" / "md_stress_strain_comparison.pdf").exists())
        self.assertTrue((self.tmp_dir / "outputs" / "figures" / "md_relative_degradation_bar.png").exists())
        self.assertTrue((self.tmp_dir / "outputs" / "figures" / "md_relative_degradation_bar.pdf").exists())


if __name__ == "__main__":
    unittest.main()
