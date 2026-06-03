import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_MAIN_MODEL = ROOT / "tests" / "fixtures" / "fake_main_model.k"
sys.path.insert(0, str(ROOT / "src"))

from lsdyna_mapping.material_mapping import build_case_matrix, compute_damage_components
from lsdyna_mapping.result_extraction import parse_matsum, parse_messag, parse_nodout


class TestLSDYNAMapping(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="lsdyna_map_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _write_minimal_mc_csv(self, outputs: Path) -> None:
        (outputs / "data").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                {
                    "case_id": "mc_3d_case",
                    "mean_erosion_depth": 75.0,
                    "max_pit_depth": 300.0,
                    "equivalent_pit_radius": 30.0,
                    "undercut_length": 5.0,
                    "roughness_Ra": 20.0,
                    "roughness_Rq": 28.0,
                    "defect_type": "surface_pit_3d",
                }
            ]
        ).to_csv(outputs / "data" / "lsdyna_equivalent_defect_params.csv", index=False)

    def _write_md_tables(self, outputs: Path) -> None:
        (outputs / "tables").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                {
                    "sample_id": "pristine",
                    "label": "Pristine Kapton",
                    "E": 2500.0,
                    "sigma_y": 70.0,
                    "sigma_max": 150.0,
                    "epsilon_f": 0.12,
                    "toughness": 10.0,
                    "elastic_fit_min": 0.0,
                    "elastic_fit_max": 0.03,
                    "stress_unit": "GPa",
                    "strain_unit": "dimensionless",
                }
            ]
        ).to_csv(outputs / "tables" / "md_extracted_parameters.csv", index=False)
        pd.DataFrame(
            [
                {
                    "sample_id": "pristine",
                    "D_E": 0.0,
                    "D_sigma_y": 0.0,
                    "D_sigma_max": 0.0,
                    "D_epsilon_f": 0.0,
                    "D_toughness": 0.0,
                    "reference_sample": "pristine",
                }
            ]
        ).to_csv(outputs / "tables" / "md_degradation_factors.csv", index=False)

    def _write_config(self, outputs: Path) -> Path:
        config = {
            "random_seed": 42,
            "output_dir": str(outputs),
            "lambda_values": [0, 4, 7],
            "lambda_values_full": [0, 4, 5, 6, 7],
            "defect_types": ["circular_pit", "edge_notch", "random_multi_pit"],
            "representative_defect_type": "edge_notch",
            "impact_positions": ["center", "offset"],
            "mc_to_lsdyna_mapping": {
                "length_scale": {
                    "value": 1.0,
                    "unit": "micrometer",
                    "note": "One MC grid cell is treated as one equivalent micrometer-scale defect unit for relative comparison, not absolute orbital erosion prediction.",
                }
            },
            "defect_metrics_csv": str(outputs / "data" / "lsdyna_equivalent_defect_params.csv"),
            "md_parameters_csv": str(outputs / "tables" / "md_extracted_parameters.csv"),
            "md_degradation_csv": str(outputs / "tables" / "md_degradation_factors.csv"),
            "representative_case_id": "mc_3d_case",
            "plate": {"length_mm": 20.0, "width_mm": 20.0, "thickness_mm": 0.05},
            "material_defaults": {"density": 1.42e-9, "poisson": 0.34},
        }
        cfg = self.tmp_dir / "lsdyna.yaml"
        cfg.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        return cfg

    def test_case_matrix_generation_success(self):
        defect_row = pd.Series(
            {
                "max_pit_depth": 300.0,
                "equivalent_pit_radius": 30.0,
                "undercut_length": 5.0,
                "roughness_Ra": 20.0,
                "roughness_Rq": 28.0,
            }
        )
        damage_inputs = {"D_AO": 0.05502, "D_UV_E": 0.16, "D_UV_sigma": 0.23, "D_UV_epsilon": 0.24}
        case_matrix, material_cards = build_case_matrix(
            lambda_values=[0, 4, 7],
            impact_positions=["center", "offset"],
            representative_defect_type="edge_notch",
            defect_row=defect_row,
            damage_inputs=damage_inputs,
            pristine_props={"E0": 2500.0, "sigma_y0": 70.0, "epsilon_f0": 0.12},
        )
        self.assertEqual(set(case_matrix["case_id"]), {"case_A_pristine", "case_B_material_degraded", "case_C_geometric_defect", "case_D_full_coupling"})
        self.assertEqual(set(case_matrix["impact_position"]), {"center", "offset"})
        self.assertEqual(set(case_matrix["lambda_value"]), {0, 4, 7})
        self.assertIn("edge_notch", set(case_matrix["defect_type"]))
        self.assertEqual(len(material_cards), 3)

    def test_damage_formula_and_bounds(self):
        values = compute_damage_components(0.05502, 0.16, 0.23, 0.24, lambda_value=4)
        self.assertAlmostEqual(values["D_AO_UV_E"], 0.05502 + 0.16 + 4 * 0.05502 * 0.16, places=8)
        with self.assertRaises(ValueError):
            compute_damage_components(0.9, 0.9, 0.9, 0.9, lambda_value=4)

    def test_result_extraction_parsers(self):
        trial_dir = self.tmp_dir / "trial_case"
        trial_dir.mkdir(parents=True, exist_ok=True)

        (trial_dir / "messag").write_text(
            """
 *** Warning 40487 (SOL+487)
     deviatoric strain of element 591 at int. point 1
       5.7019E-02 > failure crit 5.6970E-02 at time 7.0889E-05
     solid element 591  failed at time  7.0889E-05
     solid element 611  failed at time  7.1889E-05
 f a i l e d   e l e m e n t   r e p o r t  time=  7.1889E-05
     number of failed solid  elements = 2
 node 120 deleted
 N o r m a l    t e r m i n a t i o n
            """.strip(),
            encoding="utf-8",
        )
        (trial_dir / "matsum").write_text(
            """
 time =   1.0000E-04
 mat.#=    1             inten=   8.0000E-05     kinen=   6.0000E-05     eroded_ie=   9.0000E-05     eroded_ke=   0.0000E+00
 mat.#=    2             inten=   5.0000E-04     kinen=   6.0000E-01     eroded_ie=   0.0000E+00     eroded_ke=   0.0000E+00
 time =   2.0000E-04
 mat.#=    1             inten=   1.0000E-04     kinen=   6.0000E-05     eroded_ie=   1.1000E-04     eroded_ke=   0.0000E+00
            """.strip(),
            encoding="utf-8",
        )
        (trial_dir / "nodout").write_text(
            """
 nodal point  x-disp     y-disp      z-disp      x-vel
     1103  1.00000E-02 2.00000E-02-3.00000E-02 0.0
     1200 -1.00000E-02 1.00000E-02-1.00000E-02 0.0
            """.strip(),
            encoding="utf-8",
        )

        messag = parse_messag(trial_dir / "messag")
        matsum = parse_matsum(trial_dir / "matsum")
        nodout = parse_nodout(trial_dir / "nodout")

        self.assertEqual(messag["failed_elements"], 2)
        self.assertEqual(messag["deleted_nodes"], 1)
        self.assertTrue(messag["failure_flag"])
        self.assertAlmostEqual(messag["max_plastic_strain"], 5.7019e-02)
        self.assertAlmostEqual(matsum["absorbed_energy"], 2.1e-04)
        self.assertAlmostEqual(nodout["max_displacement"], (0.01**2 + 0.02**2 + 0.03**2) ** 0.5)

    def test_export_case_packages(self):
        outputs = self.tmp_dir / "outputs"
        self._write_minimal_mc_csv(outputs)
        self._write_md_tables(outputs)
        cfg = self._write_config(outputs)

        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_lsdyna_defect_cases.py"), "--config", str(cfg)], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "export_lsdyna_case_packages.py"), "--config", str(cfg)], check=True)

        index_path = outputs / "lsdyna_cases" / "case_package_index.csv"
        self.assertTrue(index_path.exists())
        index_df = pd.read_csv(index_path)
        self.assertEqual(len(index_df), 24)
        self.assertEqual(set(index_df["lambda_value"]), {0, 4, 7})
        self.assertEqual(set(index_df["impact_position"]), {"center", "offset"})
        self.assertEqual(set(index_df["case_id"]), {"case_A_pristine", "case_B_material_degraded", "case_C_geometric_defect", "case_D_full_coupling"})

        for _, row in index_df.iterrows():
            self.assertTrue((ROOT / row["input_k_path"]).exists() or (self.tmp_dir / row["input_k_path"]).exists())

        cases_root = outputs / "lsdyna_cases"
        package_dirs = [p for p in cases_root.rglob("*") if p.is_dir() and p.name.startswith("case_")]
        self.assertEqual(len(package_dirs), 24)

        for package_dir in package_dirs:
            input_k = package_dir / "input.k"
            metadata = package_dir / "case_metadata.json"
            readme = package_dir / "README_case.txt"
            self.assertTrue(input_k.exists())
            self.assertTrue(metadata.exists())
            self.assertTrue(readme.exists())
            self.assertIn("*MAT_PIECEWISE_LINEAR_PLASTICITY", input_k.read_text(encoding="utf-8"))
            md = json.loads(metadata.read_text(encoding="utf-8"))
            for key in ["D_AO", "D_UV_E", "D_UV_sigma", "D_UV_epsilon", "D_AO_UV_E", "D_AO_UV_sigma", "D_AO_UV_epsilon"]:
                self.assertGreaterEqual(md[key], 0.0)
                self.assertLess(md[key], 1.0)

        a = json.loads((cases_root / "lambda_0" / "center" / "case_A_pristine" / "case_metadata.json").read_text(encoding="utf-8"))
        b = json.loads((cases_root / "lambda_0" / "center" / "case_B_material_degraded" / "case_metadata.json").read_text(encoding="utf-8"))
        c = json.loads((cases_root / "lambda_0" / "center" / "case_C_geometric_defect" / "case_metadata.json").read_text(encoding="utf-8"))
        d = json.loads((cases_root / "lambda_0" / "center" / "case_D_full_coupling" / "case_metadata.json").read_text(encoding="utf-8"))
        self.assertFalse(a["material_degradation"])
        self.assertFalse(a["geometric_defect"])
        self.assertTrue(b["material_degradation"])
        self.assertFalse(b["geometric_defect"])
        self.assertFalse(c["material_degradation"])
        self.assertTrue(c["geometric_defect"])
        self.assertTrue(d["material_degradation"])
        self.assertTrue(d["geometric_defect"])

        self.assertTrue((outputs / "figures" / "lsdyna_case_matrix_overview.png").exists())
        self.assertTrue((outputs / "figures" / "lsdyna_case_matrix_overview.pdf").exists())

    def test_create_merge_templates_single_and_batch(self):
        outputs = self.tmp_dir / "outputs"
        self._write_minimal_mc_csv(outputs)
        self._write_md_tables(outputs)
        cfg = self._write_config(outputs)

        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_lsdyna_defect_cases.py"), "--config", str(cfg)], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "export_lsdyna_case_packages.py"), "--config", str(cfg)], check=True)

        single_case = outputs / "lsdyna_cases" / "lambda_7" / "offset" / "case_D_full_coupling"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "create_lsdyna_merge_template.py"),
                "--case-package",
                str(single_case),
            ],
            check=True,
        )

        self.assertTrue((single_case / "merge_template.k").exists())
        self.assertTrue((single_case / "merge_instructions.md").exists())
        self.assertTrue((single_case / "pre_run_checklist.md").exists())
        self.assertTrue((single_case / "post_run_extraction_template.csv").exists())
        self.assertTrue((single_case / "case_run_summary_template.csv").exists())

        merge_text = (single_case / "merge_template.k").read_text(encoding="utf-8")
        instructions_text = (single_case / "merge_instructions.md").read_text(encoding="utf-8")
        checklist_text = (single_case / "pre_run_checklist.md").read_text(encoding="utf-8")
        post_df = pd.read_csv(single_case / "post_run_extraction_template.csv")
        summary_df = pd.read_csv(single_case / "case_run_summary_template.csv")

        self.assertIn("*MAT_PIECEWISE_LINEAR_PLASTICITY", merge_text)
        self.assertIn("A vs B", instructions_text)
        self.assertIn("A vs C", instructions_text)
        self.assertIn("B vs D", instructions_text)
        self.assertIn("C vs D", instructions_text)
        self.assertIn("A vs D", instructions_text)
        self.assertIn("material ID", checklist_text)
        self.assertIn("part ID", checklist_text)
        self.assertIn("contact", checklist_text)
        self.assertIn("initial penetration", checklist_text)
        self.assertIn("timestep", checklist_text)
        self.assertIn("hourglass", checklist_text)
        self.assertEqual(post_df.columns.tolist(), [
            "case_id",
            "lambda_value",
            "impact_position",
            "defect_type",
            "material_degradation",
            "geometric_defect",
            "max_stress",
            "max_plastic_strain",
            "max_displacement",
            "absorbed_energy",
            "failed_elements",
            "deleted_nodes",
            "failure_flag",
            "notes",
        ])
        self.assertEqual(
            summary_df["comparison_group"].tolist(),
            [
                "A_vs_B_material_degradation",
                "A_vs_C_geometric_defect",
                "B_vs_D_defect_added_to_degraded_material",
                "C_vs_D_degradation_added_to_defective_geometry",
                "A_vs_D_full_coupling_effect",
            ],
        )

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "create_lsdyna_merge_template.py"),
                "--all-packages",
                str(outputs / "lsdyna_cases"),
            ],
            check=True,
        )

        package_dirs = [p for p in (outputs / "lsdyna_cases").rglob("case_*") if p.is_dir()]
        self.assertEqual(len(package_dirs), 24)
        for package_dir in package_dirs:
            self.assertTrue((package_dir / "merge_template.k").exists())
            self.assertTrue((package_dir / "merge_instructions.md").exists())
            self.assertTrue((package_dir / "pre_run_checklist.md").exists())
            self.assertTrue((package_dir / "post_run_extraction_template.csv").exists())
            self.assertTrue((package_dir / "case_run_summary_template.csv").exists())

    def test_inspect_main_lsdyna_model_outputs(self):
        outputs = self.tmp_dir / "outputs"
        self._write_minimal_mc_csv(outputs)
        self._write_md_tables(outputs)
        cfg = self._write_config(outputs)

        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_lsdyna_defect_cases.py"), "--config", str(cfg)], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "export_lsdyna_case_packages.py"), "--config", str(cfg)], check=True)

        case_a = outputs / "lsdyna_cases" / "lambda_0" / "center" / "case_A_pristine"
        case_d = outputs / "lsdyna_cases" / "lambda_7" / "offset" / "case_D_full_coupling"

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "inspect_main_lsdyna_model.py"),
                "--main-model",
                str(FIXTURE_MAIN_MODEL),
                "--case-package",
                str(case_a),
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "inspect_main_lsdyna_model.py"),
                "--main-model",
                str(FIXTURE_MAIN_MODEL),
                "--case-package",
                str(case_d),
                "--relative-include-path",
                "merge_template.k",
            ],
            check=True,
        )

        for case_dir in [case_a, case_d]:
            self.assertTrue((case_dir / "main_model_keyword_index.csv").exists())
            self.assertTrue((case_dir / "main_model_inspection_report.md").exists())
            self.assertTrue((case_dir / "main_model_merge_plan.md").exists())
            self.assertTrue((case_dir / "main_model_risk_checklist.md").exists())

        keyword_df = pd.read_csv(case_a / "main_model_keyword_index.csv")
        self.assertIn("*KEYWORD", keyword_df["keyword"].tolist())
        self.assertIn("*PART", keyword_df["keyword"].tolist())
        self.assertIn("*MAT_PIECEWISE_LINEAR_PLASTICITY", keyword_df["keyword"].tolist())
        self.assertIn("*CONTACT", keyword_df["keyword"].tolist())
        self.assertIn("*BOUNDARY", keyword_df["keyword"].tolist())
        self.assertIn("*DATABASE_BINARY_D3PLOT", keyword_df["keyword"].tolist())
        self.assertIn("*CONTROL_TIMESTEP", keyword_df["keyword"].tolist())
        self.assertIn("*END", keyword_df["keyword"].tolist())

        report_text = (case_a / "main_model_inspection_report.md").read_text(encoding="utf-8")
        self.assertIn("主模型基本信息", report_text)
        self.assertIn("已发现现有 MAT_024", report_text)

        merge_plan_a = (case_a / "main_model_merge_plan.md").read_text(encoding="utf-8")
        merge_plan_d = (case_d / "main_model_merge_plan.md").read_text(encoding="utf-8")
        risk_text = (case_d / "main_model_risk_checklist.md").read_text(encoding="utf-8")

        self.assertIn("不应修改材料参数", merge_plan_a)
        self.assertIn("替换 Kapton 材料卡", merge_plan_d)
        self.assertIn("*INCLUDE", merge_plan_d)
        self.assertIn("material ID 冲突", risk_text)
        self.assertIn("center / offset 撞击点定义不一致", risk_text)

    def test_build_minimal_validation_plan(self):
        outputs = self.tmp_dir / "outputs"
        self._write_minimal_mc_csv(outputs)
        self._write_md_tables(outputs)
        cfg = self._write_config(outputs)

        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_lsdyna_defect_cases.py"), "--config", str(cfg)], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "export_lsdyna_case_packages.py"), "--config", str(cfg)], check=True)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "build_lsdyna_validation_plan.py"),
                "--index",
                str(outputs / "lsdyna_cases" / "case_package_index.csv"),
            ],
            check=True,
        )

        baseline_csv = outputs / "lsdyna_cases" / "baseline_validation_case.csv"
        minimal_csv = outputs / "lsdyna_cases" / "minimal_6_validation_cases.csv"
        plan_md = outputs / "lsdyna_cases" / "minimal_validation_plan.md"

        self.assertTrue(baseline_csv.exists())
        self.assertTrue(minimal_csv.exists())
        self.assertTrue(plan_md.exists())

        baseline_df = pd.read_csv(baseline_csv)
        minimal_df = pd.read_csv(minimal_csv)
        plan_text = plan_md.read_text(encoding="utf-8")

        self.assertEqual(len(baseline_df), 1)
        self.assertEqual(baseline_df.iloc[0]["case_id"], "case_A_pristine")
        self.assertEqual(str(baseline_df.iloc[0]["impact_position"]), "center")
        self.assertEqual(baseline_df.iloc[0]["stage"], "single_baseline_check")

        self.assertEqual(len(minimal_df), 6)
        self.assertEqual(minimal_df["lambda_value"].tolist(), [0, 0, 7, 0, 7, 7])
        self.assertEqual(minimal_df["impact_position"].tolist(), ["center", "offset", "offset", "offset", "offset", "center"])
        self.assertEqual(
            minimal_df["case_id"].tolist(),
            [
                "case_A_pristine",
                "case_A_pristine",
                "case_B_material_degraded",
                "case_C_geometric_defect",
                "case_D_full_coupling",
                "case_D_full_coupling",
            ],
        )
        self.assertIn("只有在以上 6 个工况结果趋势合理时，再扩展到完整 24 个工况包。", plan_text)


if __name__ == "__main__":
    unittest.main()
