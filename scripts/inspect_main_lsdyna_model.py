"""Inspect a main LS-DYNA model and generate case-specific merge guidance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

KEYWORD_TYPES = {
    "*KEYWORD": "model_header",
    "*TITLE": "title",
    "*PART": "part_definition",
    "*SECTION_SOLID": "section_definition",
    "*SECTION_SHELL": "section_definition",
    "*MAT": "material_definition",
    "*MAT_PIECEWISE_LINEAR_PLASTICITY": "material_definition",
    "*NODE": "node_definition",
    "*ELEMENT": "element_definition",
    "*ELEMENT_SOLID": "element_definition",
    "*ELEMENT_SHELL": "element_definition",
    "*CONTACT": "contact_definition",
    "*BOUNDARY": "boundary_definition",
    "*INITIAL_VELOCITY": "initial_condition",
    "*DATABASE_BINARY_D3PLOT": "database_output",
    "*DATABASE_GLSTAT": "database_output",
    "*DATABASE_MATSUM": "database_output",
    "*DATABASE_NODOUT": "database_output",
    "*CONTROL_TIMESTEP": "control_definition",
    "*END": "model_end",
}


def normalize_keyword(line: str) -> str | None:
    """Return the normalized LS-DYNA keyword if the line starts with one."""
    stripped = line.strip()
    if not stripped.startswith("*"):
        return None
    upper = stripped.upper()
    for keyword in KEYWORD_TYPES:
        if upper == keyword or upper.startswith(f"{keyword} "):
            return keyword
    if upper.startswith("*MAT_") and "*MAT" in KEYWORD_TYPES:
        return "*MAT"
    if upper.startswith("*CONTACT") and "*CONTACT" in KEYWORD_TYPES:
        return "*CONTACT"
    if upper.startswith("*BOUNDARY") and "*BOUNDARY" in KEYWORD_TYPES:
        return "*BOUNDARY"
    return None


def keyword_note(keyword: str) -> str:
    """Return a short note for a recognized keyword."""
    notes = {
        "*PART": "Part definitions start here",
        "*MAT": "Material region detected",
        "*MAT_PIECEWISE_LINEAR_PLASTICITY": "Existing MAT_024 found",
        "*NODE": "Node block detected",
        "*ELEMENT": "Generic element block detected",
        "*ELEMENT_SOLID": "Solid elements detected",
        "*ELEMENT_SHELL": "Shell elements detected",
        "*CONTACT": "Contact definitions detected",
        "*BOUNDARY": "Boundary conditions detected",
        "*DATABASE_BINARY_D3PLOT": "Binary plot output detected",
        "*DATABASE_GLSTAT": "Global statistics output detected",
        "*DATABASE_MATSUM": "Material summary output detected",
        "*DATABASE_NODOUT": "Node output detected",
        "*CONTROL_TIMESTEP": "Timestep control detected",
        "*END": "Insert include before this line if using include method",
    }
    return notes.get(keyword, "")


def inspect_main_model(main_model: Path) -> tuple[list[str], pd.DataFrame]:
    """Inspect the main model and return raw lines and a keyword index table."""
    lines = main_model.read_text(encoding="utf-8").splitlines()
    rows: list[dict[str, object]] = []
    for line_number, raw_line in enumerate(lines, start=1):
        keyword = normalize_keyword(raw_line)
        if keyword is None:
            continue
        rows.append(
            {
                "keyword": keyword,
                "line_number": line_number,
                "raw_line": raw_line.strip(),
                "section_type": KEYWORD_TYPES[keyword],
                "notes": keyword_note(keyword),
            }
        )
    return lines, pd.DataFrame(rows, columns=["keyword", "line_number", "raw_line", "section_type", "notes"])


def first_lines(index_df: pd.DataFrame, keywords: list[str]) -> list[int]:
    """Return sorted line numbers for the selected keywords."""
    mask = index_df["keyword"].isin(keywords)
    return index_df.loc[mask, "line_number"].astype(int).tolist()


def bool_mark(index_df: pd.DataFrame, keywords: list[str]) -> bool:
    """Whether any of the specified keywords exist."""
    return bool(index_df["keyword"].isin(keywords).any())


def build_inspection_report(main_model: Path, lines: list[str], index_df: pd.DataFrame) -> str:
    """Build the main model inspection report."""
    summary_rows = [
        ("*KEYWORD", first_lines(index_df, ["*KEYWORD"])),
        ("*PART", first_lines(index_df, ["*PART"])),
        ("*SECTION_SOLID / *SECTION_SHELL", first_lines(index_df, ["*SECTION_SOLID", "*SECTION_SHELL"])),
        ("*MAT / *MAT_PIECEWISE_LINEAR_PLASTICITY", first_lines(index_df, ["*MAT", "*MAT_PIECEWISE_LINEAR_PLASTICITY"])),
        ("*NODE", first_lines(index_df, ["*NODE"])),
        ("*ELEMENT / *ELEMENT_SOLID / *ELEMENT_SHELL", first_lines(index_df, ["*ELEMENT", "*ELEMENT_SOLID", "*ELEMENT_SHELL"])),
        ("*CONTACT", first_lines(index_df, ["*CONTACT"])),
        ("*BOUNDARY", first_lines(index_df, ["*BOUNDARY"])),
        (
            "*DATABASE_*",
            first_lines(
                index_df,
                ["*DATABASE_BINARY_D3PLOT", "*DATABASE_GLSTAT", "*DATABASE_MATSUM", "*DATABASE_NODOUT"],
            ),
        ),
        ("*CONTROL_TIMESTEP", first_lines(index_df, ["*CONTROL_TIMESTEP"])),
        ("*END", first_lines(index_df, ["*END"])),
    ]

    table_lines = [
        "| 关键字类别 | 行号 |",
        "|---|---|",
    ]
    for label, rows in summary_rows:
        table_lines.append(f"| {label} | {', '.join(map(str, rows)) if rows else '未发现'} |")

    has_mat024 = bool_mark(index_df, ["*MAT_PIECEWISE_LINEAR_PLASTICITY"])
    if has_mat024:
        material_check = "\n".join(
            [
                "- 已发现现有 MAT_024。",
                "- 请确认 Kapton part 当前使用的 material ID。",
                "- 若要替换材料参数，应替换对应 MID 的 E、SIGY、FAIL。",
                "- 不要新增一个未被 Part 引用的材料卡。",
            ]
        )
    else:
        material_check = "\n".join(
            [
                "- 主模型中未发现 MAT_024。",
                "- 需要新增 MAT_024。",
                "- 并把 Kapton 对应 *PART 的 MID 改成新材料 ID。",
            ]
        )

    return f"""# 主模型检查报告

## 主模型基本信息

- 文件路径: `{main_model}`
- 总行数: {len(lines)}
- 是否存在 *KEYWORD: {bool_mark(index_df, ["*KEYWORD"])}
- 是否存在 *END: {bool_mark(index_df, ["*END"])}
- 是否存在 *PART: {bool_mark(index_df, ["*PART"])}
- 是否存在 *MAT: {bool_mark(index_df, ["*MAT", "*MAT_PIECEWISE_LINEAR_PLASTICITY"])}
- 是否存在 *CONTACT: {bool_mark(index_df, ["*CONTACT"])}
- 是否存在 *BOUNDARY: {bool_mark(index_df, ["*BOUNDARY"])}
- 是否存在 *DATABASE: {bool_mark(index_df, ["*DATABASE_BINARY_D3PLOT", "*DATABASE_GLSTAT", "*DATABASE_MATSUM", "*DATABASE_NODOUT"])}
- 是否存在 *CONTROL_TIMESTEP: {bool_mark(index_df, ["*CONTROL_TIMESTEP"])}

## 已识别关键区域

{chr(10).join(table_lines)}

## 材料卡检查

{material_check}

## Part / Material ID 风险

- 请手动确认 Kapton 薄膜的 part ID。
- 请手动确认 Kapton 薄膜当前 material ID。
- 请手动确认 Kapton 薄膜的 section ID。
- 请手动确认弹丸 part ID。
- 请手动确认接触定义是否覆盖弹丸和薄膜。

## 插入建议

- 如果采用手工替换材料卡，建议在现有 *MAT 区域替换。
- 如果采用 *INCLUDE，建议在 *END 之前插入 include。
- 不能通过 include 重复定义冲突的 material ID。
- 几何缺陷不能只靠注释，必须在 LS-PrePost 或前处理脚本中实际修改网格。
"""


def case_strategy(metadata: dict) -> tuple[str, str]:
    """Return case-specific merge strategy and comparison role."""
    case_id = metadata["case_id"]
    if case_id == "case_A_pristine":
        return (
            "不应修改材料参数；不应引入几何缺陷；只用于验证主模型基准稳定性；如果 input.k 中有材料卡，仅用于核对，不建议替换主模型材料。",
            "建议优先作为首个基准试算工况。",
        )
    if case_id == "case_B_material_degraded":
        return (
            "替换 Kapton 材料卡中的 E、SIGY、FAIL；不修改几何。",
            "用于与 Case A 对比材料退化效应。",
        )
    if case_id == "case_C_geometric_defect":
        return (
            "保持 Kapton 原材料参数；根据 defect_type 修改几何。",
            "用于与 Case A 对比几何缺陷效应。",
        )
    return (
        "替换 Kapton 材料卡；同时根据 defect_type 修改几何。",
        "用于与 Case A/B/C 对比完整耦合效应。",
    )


def insertion_advice(index_df: pd.DataFrame) -> tuple[str, str]:
    """Return material replacement and include insertion advice."""
    mat_rows = first_lines(index_df, ["*MAT", "*MAT_PIECEWISE_LINEAR_PLASTICITY"])
    end_rows = first_lines(index_df, ["*END"])

    material_advice = (
        f"建议优先在第 {mat_rows[0]} 行附近的现有 *MAT 区域替换或并入材料卡。"
        if mat_rows
        else "主模型中未发现 *MAT 区域，需要新增材料卡并同步检查 Part 的 MID。"
    )

    include_advice = (
        f"如果使用 *INCLUDE，建议在第 {end_rows[0]} 行的 *END 之前插入。"
        if end_rows
        else "主模型中未发现 *END，模型格式可能不完整，建议先修正主模型结构。"
    )
    return material_advice, include_advice


def lsprepost_guidance(metadata: dict) -> str:
    """Return LS-PrePost modeling guidance for the current defect type."""
    defect_type = metadata["defect_type"]
    h_max_mm = metadata["max_pit_depth"] * 1e-3
    r_eq_mm = metadata["equivalent_pit_radius"] * 1e-3
    undercut_mm = metadata["undercut_length"] * 1e-3
    ra_mm = metadata["roughness_Ra"] * 1e-3

    if defect_type == "edge_notch":
        return "\n".join(
            [
                "- 找到偏置撞击危险区域或边界附近区域。",
                f"- 以 undercut_length_mm = {undercut_mm:.6f} 作为边缘缺口长度。",
                f"- 以 h_max_mm = {h_max_mm:.6f} 作为缺口深度。",
                "- 保证缺口区域网格质量。",
                "- 确保弹丸初始位置不与缺陷区域发生初始穿透。",
            ]
        )
    if defect_type == "circular_pit":
        return "\n".join(
            [
                f"- 以 r_eq_mm = {r_eq_mm:.6f} 作为半径。",
                f"- 以 h_max_mm = {h_max_mm:.6f} 作为深度。",
                "- 在撞击点附近生成浅坑。",
            ]
        )
    if defect_type == "random_multi_pit":
        return "\n".join(
            [
                "- 在撞击邻域生成多坑阵列。",
                f"- 坑深不超过 h_max_mm = {h_max_mm:.6f}。",
                f"- 粗糙度目标接近 Ra_mm = {ra_mm:.6f}。",
            ]
        )
    return "- 本工况不应引入几何缺陷。"


def build_merge_plan(main_model: Path, metadata: dict, index_df: pd.DataFrame, relative_include_path: str | None) -> str:
    """Build the case-specific merge plan."""
    strategy, role_note = case_strategy(metadata)
    material_advice, include_advice = insertion_advice(index_df)
    include_block = ""
    if relative_include_path:
        include_block = f"""
## INCLUDE 语句建议

```text
*INCLUDE
{relative_include_path}
```

建议将上面的 include 放在 *END 前。
"""

    h_max_mm = metadata["max_pit_depth"] * 1e-3
    r_eq_mm = metadata["equivalent_pit_radius"] * 1e-3
    undercut_mm = metadata["undercut_length"] * 1e-3
    ra_mm = metadata["roughness_Ra"] * 1e-3
    rq_mm = metadata["roughness_Rq"] * 1e-3

    return f"""# 主模型具体合并计划

## 当前 case 信息

- case_id: {metadata["case_id"]}
- lambda_value: {metadata["lambda_value"]}
- impact_position: {metadata["impact_position"]}
- defect_type: {metadata["defect_type"]}
- material_degradation: {metadata["material_degradation"]}
- geometric_defect: {metadata["geometric_defect"]}
- E: {metadata["E"]}
- sigma_y: {metadata["sigma_y"]}
- epsilon_f: {metadata["epsilon_f"]}
- E_ratio: {metadata["E_ratio"]}
- sigma_y_ratio: {metadata["sigma_y_ratio"]}
- epsilon_f_ratio: {metadata["epsilon_f_ratio"]}
- h_max_mm: {h_max_mm:.6f}
- r_eq_mm: {r_eq_mm:.6f}
- undercut_length_mm: {undercut_mm:.6f}
- Ra_mm: {ra_mm:.6f}
- Rq_mm: {rq_mm:.6f}

## 合并策略

- {strategy}
- {role_note}

## 插入位置建议

- {material_advice}
- {include_advice}
- 主模型路径: `{main_model}`

## LS-PrePost 操作建议

{lsprepost_guidance(metadata)}
{include_block}
"""


def build_risk_checklist() -> str:
    """Build a concrete main-model risk checklist."""
    items = [
        "material ID 冲突",
        "part ID 未指向新材料",
        "section ID 不匹配",
        "include 文件重复定义",
        "几何缺陷没有真实进入网格",
        "初始穿透",
        "接触未覆盖",
        "边界条件被误删",
        "timestep 过小或计算不稳定",
        "hourglass 能量过高",
        "单元畸变",
        "d3plot 未输出",
        "glstat / matsum 未输出",
        "A/B/C/D 网格不一致导致不可比",
        "center / offset 撞击点定义不一致",
    ]
    body = "\n".join(f"- [ ] {item}" for item in items)
    return f"# 主模型风险检查清单\n\n{body}\n"


def run_inspection(main_model: Path, case_package: Path, relative_include_path: str | None) -> dict[str, Path]:
    """Inspect one main model for one case package and write report files."""
    lines, index_df = inspect_main_model(main_model)
    metadata_path = case_package / "case_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing case_metadata.json in {case_package}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    keyword_index_path = case_package / "main_model_keyword_index.csv"
    inspection_report_path = case_package / "main_model_inspection_report.md"
    merge_plan_path = case_package / "main_model_merge_plan.md"
    risk_checklist_path = case_package / "main_model_risk_checklist.md"

    index_df.to_csv(keyword_index_path, index=False)
    inspection_report_path.write_text(build_inspection_report(main_model, lines, index_df), encoding="utf-8")
    merge_plan_path.write_text(build_merge_plan(main_model, metadata, index_df, relative_include_path), encoding="utf-8")
    risk_checklist_path.write_text(build_risk_checklist(), encoding="utf-8")

    return {
        "keyword_index": keyword_index_path,
        "inspection_report": inspection_report_path,
        "merge_plan": merge_plan_path,
        "risk_checklist": risk_checklist_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a main LS-DYNA model and generate case-specific merge guidance.")
    parser.add_argument("--main-model", required=True, help="Path to the main LS-DYNA .k model.")
    parser.add_argument("--case-package", required=True, help="Path to a generated LS-DYNA case package.")
    parser.add_argument("--relative-include-path", default=None, help="Optional include path to show in the merge plan.")
    args = parser.parse_args()

    run_inspection(Path(args.main_model), Path(args.case_package), args.relative_include_path)


if __name__ == "__main__":
    main()
