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

from mc_erosion.erosion_2d import simulate_erosion_2d
from mc_erosion.erosion_3d import simulate_erosion_3d


class TestMCErosion(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="mc_erosion_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_fixed_seed_is_reproducible_2d(self):
        config = {
            "random_seed": 11,
            "grid_width": 30,
            "grid_height": 20,
            "num_steps": 8,
            "ao_events_per_step": 8,
            "p_erosion": 0.45,
            "p_undercut": 0.20,
            "edge_factor": 0.25,
            "erosion_increment": 1.0,
            "pinhole_enabled": True,
            "pinhole_count": 1,
            "pinhole_radius": 2,
            "save_interval": 4,
        }
        a = simulate_erosion_2d(config, progress=False)
        b = simulate_erosion_2d(config, progress=False)
        self.assertTrue((a["grid"] == b["grid"]).all())
        self.assertEqual(a["history"], b["history"])

    def test_material_loss_fraction_is_monotonic(self):
        result = simulate_erosion_2d(
            {
                "random_seed": 7,
                "grid_width": 24,
                "grid_height": 18,
                "num_steps": 10,
                "ao_events_per_step": 5,
                "p_erosion": 0.5,
                "p_undercut": 0.2,
                "edge_factor": 0.3,
                "erosion_increment": 1.0,
                "pinhole_enabled": False,
                "pinhole_count": 0,
                "pinhole_radius": 0,
                "save_interval": 5,
            },
            progress=False,
        )
        losses = [row["material_loss_fraction"] for row in result["history"]]
        self.assertTrue(all(b >= a for a, b in zip(losses, losses[1:])))

    def test_non_negative_depth_and_roughness(self):
        result_2d = simulate_erosion_2d(
            {
                "random_seed": 3,
                "grid_width": 20,
                "grid_height": 16,
                "num_steps": 6,
                "ao_events_per_step": 4,
                "p_erosion": 0.4,
                "p_undercut": 0.1,
                "edge_factor": 0.2,
                "erosion_increment": 1.0,
                "pinhole_enabled": False,
                "pinhole_count": 0,
                "pinhole_radius": 0,
                "save_interval": 3,
            },
            progress=False,
        )
        result_3d = simulate_erosion_3d(
            {
                "random_seed": 3,
                "grid_width": 18,
                "grid_height": 18,
                "num_steps": 6,
                "ao_events_per_step": 5,
                "p_erosion": 0.35,
                "p_undercut": 0.2,
                "edge_factor": 0.3,
                "erosion_increment": 0.8,
                "pinhole_enabled": False,
                "pinhole_count": 0,
                "pinhole_radius": 0,
                "save_interval": 3,
            },
            progress=False,
        )
        self.assertGreaterEqual(result_2d["history"][-1]["max_pit_depth"], 0.0)
        self.assertGreaterEqual(result_2d["history"][-1]["surface_roughness_Rq"], 0.0)
        self.assertGreaterEqual(result_3d["history"][-1]["max_depth"], 0.0)
        self.assertGreaterEqual(result_3d["history"][-1]["Rq"], 0.0)

    def test_scripts_write_expected_csv_columns(self):
        output_dir = self.tmp_dir / "outputs"

        config_2d = {
            "case_id": "test_mc_2d",
            "random_seed": 42,
            "grid_width": 24,
            "grid_height": 18,
            "num_steps": 5,
            "ao_events_per_step": 4,
            "p_erosion": 0.45,
            "p_undercut": 0.15,
            "edge_factor": 0.3,
            "erosion_increment": 1.0,
            "pinhole_enabled": True,
            "pinhole_count": 1,
            "pinhole_radius": 2,
            "save_interval": 2,
            "output_dir": str(output_dir),
        }
        config_3d = {
            "case_id": "test_mc_3d",
            "random_seed": 42,
            "grid_width": 22,
            "grid_height": 22,
            "num_steps": 5,
            "ao_events_per_step": 4,
            "p_erosion": 0.35,
            "p_undercut": 0.2,
            "edge_factor": 0.25,
            "erosion_increment": 0.7,
            "pinhole_enabled": False,
            "pinhole_count": 0,
            "pinhole_radius": 0,
            "save_interval": 2,
            "output_dir": str(output_dir),
        }

        cfg2 = self.tmp_dir / "mc2d.yaml"
        cfg3 = self.tmp_dir / "mc3d.yaml"
        cfg2.write_text(yaml.safe_dump(config_2d, sort_keys=False), encoding="utf-8")
        cfg3.write_text(yaml.safe_dump(config_3d, sort_keys=False), encoding="utf-8")

        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_mc_2d.py"), "--config", str(cfg2)], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_mc_3d.py"), "--config", str(cfg3)], check=True)

        mc2_path = output_dir / "data" / "mc_2d_metrics.csv"
        mc3_path = output_dir / "data" / "mc_3d_metrics.csv"
        defect_path = output_dir / "data" / "lsdyna_equivalent_defect_params.csv"

        self.assertTrue(mc2_path.exists())
        self.assertTrue(mc3_path.exists())
        self.assertTrue(defect_path.exists())

        mc2_cols = set(pd.read_csv(mc2_path).columns)
        mc3_cols = set(pd.read_csv(mc3_path).columns)
        defect_cols = set(pd.read_csv(defect_path).columns)

        self.assertTrue(
            {
                "step",
                "mean_erosion_depth",
                "max_pit_depth",
                "pit_width",
                "undercut_length",
                "material_loss_fraction",
                "surface_roughness_Ra",
                "surface_roughness_Rq",
            }.issubset(mc2_cols)
        )
        self.assertTrue(
            {
                "step",
                "mean_depth",
                "max_depth",
                "Ra",
                "Rq",
                "pit_density",
                "damaged_area_fraction",
                "equivalent_defect_radius",
                "equivalent_defect_depth",
            }.issubset(mc3_cols)
        )
        self.assertTrue(
            {
                "case_id",
                "mean_erosion_depth",
                "max_pit_depth",
                "equivalent_pit_radius",
                "undercut_length",
                "roughness_Ra",
                "roughness_Rq",
                "defect_type",
            }.issubset(defect_cols)
        )


if __name__ == "__main__":
    unittest.main()
