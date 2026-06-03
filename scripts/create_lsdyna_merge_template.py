"""Create merge-template helper files for LS-DYNA case packages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

POST_RUN_COLUMNS = [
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
]

SUMMARY_COLUMNS = [
    "comparison_group",
    "baseline_case",
    "target_case",
    "metric",
    "baseline_value",
    "target_value",
    "relative_change_percent",
    "interpretation",
]

SUMMARY_GROUPS = [
    ("A_vs_B_material_degradation", "case_A_pristine", "case_B_material_degraded"),
    ("A_vs_C_geometric_defect", "case_A_pristine", "case_C_geometric_defect"),
    ("B_vs_D_defect_added_to_degraded_material", "case_B_material_degraded", "case_D_full_coupling"),
    ("C_vs_D_degradation_added_to_defective_geometry", "case_C_geometric_defect", "case_D_full_coupling"),
    ("A_vs_D_full_coupling_effect", "case_A_pristine", "case_D_full_coupling"),
]


def load_case_context(case_package: Path) -> tuple[dict, str]:
    """Load metadata and input keyword fragment from one case package."""
    metadata_path = case_package / "case_metadata.json"
    input_path = case_package / "input.k"
    if not metadata_path.exists() or not input_path.exists():
        raise FileNotFoundError(f"Incomplete case package: {case_package}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    input_text = input_path.read_text(encoding="utf-8")
    return metadata, input_text


def defect_modeling_note(metadata: dict) -> str:
    """Return a defect-type-specific modeling note."""
    if not metadata["geometric_defect"]:
        return "No geometric defect should be applied for this case."
    defect_type = metadata["defect_type"]
    if defect_type == "circular_pit":
        return "circular_pit should be built as a circular pit in the Kapton impact region."
    if defect_type == "edge_notch":
        return "edge_notch should be built as an edge semi-circular notch / lateral undercut defect near the offset-risk region."
    return "random_multi_pit should be built as a multi-pit array or roughened defect zone near the impact neighborhood."


def build_merge_template(metadata: dict, input_text: str, main_model_template: str | None) -> str:
    """Build a merge-ready keyword fragment template."""
    main_model_line = (
        f"$ Reference main model template: {main_model_template}"
        if main_model_template
        else "$ No main model template was provided. Merge this fragment manually into the target LS-DYNA master model."
    )

    h_max_mm = metadata["max_pit_depth"] * 1e-3
    r_eq_mm = metadata["equivalent_pit_radius"] * 1e-3
    undercut_length_mm = metadata["undercut_length"] * 1e-3
    ra_mm = metadata["roughness_Ra"] * 1e-3
    rq_mm = metadata["roughness_Rq"] * 1e-3

    lines = [
        "*KEYWORD",
        "$ Auto-generated LS-DYNA merge template for thesis case-package workflow",
        "$ This file is a keyword fragment / case package and must be merged into the main LS-DYNA mesh model.",
        "$ Do not redefine existing nodes or elements in the main model.",
        "$ Check part ID, material ID, and section ID conflicts before merge.",
        main_model_line,
        "$",
        "$ Recommended insertion positions",
        "$ - Place the material card fragment in the main model *MAT region.",
        "$ - Execute defect geometry changes during preprocessing, not by keyword insertion alone.",
        "$ - If a parameterized meshing workflow is used, rebuild the local mesh using h_max_mm, r_eq_mm, and undercut_length_mm.",
        "$ - Please verify the unit system against the main model before solving.",
        "$",
        "$ --- MATERIAL CARD FRAGMENT START ---",
        input_text.strip(),
        "$ --- MATERIAL CARD FRAGMENT END ---",
        "$",
        "$ Defect parameter block",
        f"$ case_id = {metadata['case_id']}",
        f"$ lambda_value = {metadata['lambda_value']}",
        f"$ impact_position = {metadata['impact_position']}",
        f"$ defect_type = {metadata['defect_type']}",
        f"$ h_max_mm = {h_max_mm:.6f}",
        f"$ r_eq_mm = {r_eq_mm:.6f}",
        f"$ undercut_length_mm = {undercut_length_mm:.6f}",
        f"$ Ra_mm = {ra_mm:.6f}",
        f"$ Rq_mm = {rq_mm:.6f}",
        f"$ {defect_modeling_note(metadata)}",
        "$",
        "$ Merge strategy A",
        "$ - Manually copy the material card and defect parameter comments into the main model.",
        "$ Merge strategy B",
        "$ - Use *INCLUDE from the main model to reference this fragment.",
        "$ - If *INCLUDE is used, do not duplicate conflicting *CONTROL, *DATABASE, *NODE, or *ELEMENT blocks.",
        "$ - Geometry defects must still be represented explicitly in the mesh.",
        "*END",
    ]
    return "\n".join(lines) + "\n"


def build_merge_instructions(metadata: dict, main_model_template: str | None) -> str:
    """Build a Chinese merge instruction document for one case package."""
    main_model_desc = main_model_template or "未提供主模型模板路径，请手动指定目标 .k 文件"
    h_max_mm = metadata["max_pit_depth"] * 1e-3
    r_eq_mm = metadata["equivalent_pit_radius"] * 1e-3
    undercut_length_mm = metadata["undercut_length"] * 1e-3
    ra_mm = metadata["roughness_Ra"] * 1e-3
    rq_mm = metadata["roughness_Rq"] * 1e-3

    return f"""# 主模型合并说明

## 本工况基本信息

- case_id: {metadata["case_id"]}
- lambda_value: {metadata["lambda_value"]}
- impact_position: {metadata["impact_position"]}
- material_degradation: {metadata["material_degradation"]}
- geometric_defect: {metadata["geometric_defect"]}
- defect_type: {metadata["defect_type"]}
- E_ratio: {metadata["E_ratio"]}
- sigma_y_ratio: {metadata["sigma_y_ratio"]}
- epsilon_f_ratio: {metadata["epsilon_f_ratio"]}
- h_max_mm: {h_max_mm:.6f}
- r_eq_mm: {r_eq_mm:.6f}
- undercut_length_mm: {undercut_length_mm:.6f}
- Ra_mm: {ra_mm:.6f}
- Rq_mm: {rq_mm:.6f}
- 主模型模板: {main_model_desc}

## 合并主模型的步骤

1. 备份主模型 `.k` 文件。
2. 确认主模型单位制，并与当前工况包中的材料和缺陷参数保持一致。
3. 确认 Kapton 薄膜对应的 part ID、material ID、section ID。
4. 将本工况包中的 MAT_024 片段替换或并入主模型材料区。
5. 根据 `defect_type` 在 LS-PrePost 或建模脚本中修改几何缺陷。
6. 检查接触、初始穿透和边界条件是否保持与基准工况一致。
7. 先运行单工况试算，再决定是否批量提交。
8. 检查 `d3plot`、`glstat`、`matsum`、`rcforc`、`nodout` 或自定义输出是否齐全。

## 不同 case 的对比关系

- A vs B：材料参数退化影响。
- A vs C：几何缺陷影响。
- B vs D：几何缺陷在退化材料中的附加影响。
- C vs D：材料退化在缺陷模型中的附加影响。
- A vs D：完整耦合效应。

## 中心撞击与偏置撞击解读

- `center` 用于基准响应分析。
- `offset` 用于放大边界反射、剪切波叠加和局部应力集中。
- `edge_notch` 更适合与 `offset` 工况联动分析。

## 结果解释边界

- 失效单元数不是裂纹真实面积。
- 节点删除数仅用于相同网格和相同边界下的相对比较。
- lambda 不是材料常数，而是耦合敏感性参数。
- MC 缺陷尺寸属于等效映射，不代表绝对轨道侵蚀尺寸。
- MAT_024 是等效弹塑性模型，不能完整描述 Kapton 黏弹性与速率效应。
"""


def build_pre_run_checklist() -> str:
    """Build a pre-run checklist markdown document."""
    items = [
        "单位制是否一致",
        "material ID 是否冲突",
        "part ID 是否冲突",
        "section ID 是否冲突",
        "Kapton part 是否使用了正确材料卡",
        "缺陷几何是否真实进入网格",
        "是否存在 initial penetration",
        "contact 是否覆盖弹丸与薄膜",
        "四周边界是否固定",
        "撞击速度方向是否正确",
        "center / offset 位置是否正确",
        "timestep 是否稳定",
        "hourglass 能量是否需要监控",
        "d3plot / glstat / matsum 是否输出",
        "A/B/C/D 是否保持网格、边界和弹丸速度一致",
    ]
    body = "\n".join(f"- [ ] {item}" for item in items)
    return f"# 运行前检查清单\n\n{body}\n"


def build_post_run_template(metadata: dict) -> pd.DataFrame:
    """Build an empty post-run extraction template with required columns."""
    row = {
        "case_id": metadata["case_id"],
        "lambda_value": metadata["lambda_value"],
        "impact_position": metadata["impact_position"],
        "defect_type": metadata["defect_type"],
        "material_degradation": metadata["material_degradation"],
        "geometric_defect": metadata["geometric_defect"],
        "max_stress": "",
        "max_plastic_strain": "",
        "max_displacement": "",
        "absorbed_energy": "",
        "failed_elements": "",
        "deleted_nodes": "",
        "failure_flag": "",
        "notes": "",
    }
    return pd.DataFrame([row], columns=POST_RUN_COLUMNS)


def build_case_run_summary_template() -> pd.DataFrame:
    """Build a comparison summary template with preset comparison groups."""
    rows = [
        {
            "comparison_group": group,
            "baseline_case": baseline,
            "target_case": target,
            "metric": "",
            "baseline_value": "",
            "target_value": "",
            "relative_change_percent": "",
            "interpretation": "",
        }
        for group, baseline, target in SUMMARY_GROUPS
    ]
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def generate_for_case_package(case_package: Path, main_model_template: str | None) -> None:
    """Generate all merge helper files for a single case package."""
    metadata, input_text = load_case_context(case_package)

    (case_package / "merge_template.k").write_text(
        build_merge_template(metadata, input_text, main_model_template),
        encoding="utf-8",
    )
    (case_package / "merge_instructions.md").write_text(
        build_merge_instructions(metadata, main_model_template),
        encoding="utf-8",
    )
    (case_package / "pre_run_checklist.md").write_text(build_pre_run_checklist(), encoding="utf-8")
    build_post_run_template(metadata).to_csv(case_package / "post_run_extraction_template.csv", index=False)
    build_case_run_summary_template().to_csv(case_package / "case_run_summary_template.csv", index=False)


def iter_case_packages(root: Path) -> Iterable[Path]:
    """Yield all case-package directories beneath the provided root."""
    for path in root.rglob("case_*"):
        if path.is_dir():
            yield path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create LS-DYNA main-model merge templates for one or many case packages.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--case-package", help="Path to a single LS-DYNA case package directory.")
    group.add_argument("--all-packages", help="Root directory that contains all LS-DYNA case packages.")
    parser.add_argument("--main-model-template", default=None, help="Optional path to the main LS-DYNA model template.")
    args = parser.parse_args()

    if args.case_package:
        generate_for_case_package(Path(args.case_package), args.main_model_template)
    else:
        for case_package in iter_case_packages(Path(args.all_packages)):
            generate_for_case_package(case_package, args.main_model_template)


if __name__ == "__main__":
    main()
