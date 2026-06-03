#!/usr/bin/env python3
"""Build a minimal staged validation plan for LS-DYNA case packages."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


BASELINE_CASE = ("lambda_0", "center", "case_A_pristine")

MINIMAL_SIX = [
    ("lambda_0", "center", "case_A_pristine", "中心基准", "检查网格/接触/边界/速度方向/输出是否稳定"),
    ("lambda_0", "offset", "case_A_pristine", "偏置基准", "确认偏置撞击设置与中心基准相比仅改变撞击位置"),
    ("lambda_7", "offset", "case_B_material_degraded", "仅材料退化", "验证材料退化单独作用是否合理"),
    ("lambda_0", "offset", "case_C_geometric_defect", "仅几何缺陷", "验证缺陷几何单独作用是否合理"),
    ("lambda_7", "offset", "case_D_full_coupling", "最危险完整耦合", "优先观察最强耦合、偏置撞击下的破坏模式"),
    ("lambda_7", "center", "case_D_full_coupling", "中心完整耦合对照", "与偏置完整耦合对比，区分撞击位置效应"),
]


def build_rows(index_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    lookup = {
        (row["package_path"].split("\\")[-3], row["impact_position"], row["case_id"]): row
        for _, row in index_df.iterrows()
    }

    baseline_key = BASELINE_CASE
    if baseline_key not in lookup:
        raise KeyError(f"Baseline case {baseline_key} not found in case package index.")

    baseline = lookup[baseline_key]
    baseline_df = pd.DataFrame(
        [
            {
                "run_order": 1,
                "package_path": baseline["package_path"],
                "lambda_dir": baseline_key[0],
                "impact_position": baseline["impact_position"],
                "case_id": baseline["case_id"],
                "stage": "single_baseline_check",
                "purpose": "完好材料 + 无几何缺陷 + 中心撞击",
                "why_run_first": "如果该基准工况不稳定，后续所有退化/缺陷工况都没有比较意义。",
                "checks": "网格、接触、边界、弹丸速度方向、时间步、d3plot/glstat/matsum 输出",
            }
        ]
    )

    rows = []
    for i, (lam_dir, impact, case_id, label, purpose) in enumerate(MINIMAL_SIX, start=1):
        key = (lam_dir, impact, case_id)
        if key not in lookup:
            raise KeyError(f"Validation case {key} not found in case package index.")
        row = lookup[key]
        rows.append(
            {
                "run_order": i,
                "package_path": row["package_path"],
                "lambda_dir": lam_dir,
                "lambda_value": row["lambda_value"],
                "impact_position": row["impact_position"],
                "case_id": row["case_id"],
                "label": label,
                "purpose": purpose,
                "material_degradation": row["material_degradation"],
                "geometric_defect": row["geometric_defect"],
                "defect_type": row["defect_type"],
                "input_k_path": row["input_k_path"],
            }
        )
    return baseline_df, pd.DataFrame(rows)


def write_markdown(baseline_df: pd.DataFrame, six_df: pd.DataFrame, out_md: Path) -> None:
    base = baseline_df.iloc[0]
    lines = [
        "# LS-DYNA Minimal Validation Plan",
        "",
        "## Step 1: Single Baseline Check",
        "",
        f"- 工况: `{base['lambda_dir']} / {base['impact_position']} / {base['case_id']}`",
        f"- 目的: {base['purpose']}",
        f"- 先检查: {base['checks']}",
        f"- 原因: {base['why_run_first']}",
        "",
        "## Step 2: Minimal Six Validation Cases",
        "",
        "| 顺序 | 工况 | 作用 | 几何缺陷 | 材料退化 |",
        "|---:|---|---|---|---|",
    ]
    for _, row in six_df.iterrows():
        lines.append(
            f"| {row['run_order']} | `{row['lambda_dir']} / {row['impact_position']} / {row['case_id']}` | "
            f"{row['purpose']} | {row['defect_type']} | "
            f"{'是' if row['material_degradation'] else '否'} |"
        )

    lines += [
        "",
        "## Expansion Rule",
        "",
        "只有在以上 6 个工况结果趋势合理时，再扩展到完整 24 个工况包。",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build staged LS-DYNA validation plan.")
    parser.add_argument(
        "--index",
        default="outputs/lsdyna_cases/case_package_index.csv",
        help="Path to case_package_index.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    index_path = Path(args.index)
    index_df = pd.read_csv(index_path)

    baseline_df, six_df = build_rows(index_df)
    out_dir = index_path.parent
    baseline_csv = out_dir / "baseline_validation_case.csv"
    six_csv = out_dir / "minimal_6_validation_cases.csv"
    plan_md = out_dir / "minimal_validation_plan.md"

    baseline_df.to_csv(baseline_csv, index=False, encoding="utf-8-sig")
    six_df.to_csv(six_csv, index=False, encoding="utf-8-sig")
    write_markdown(baseline_df, six_df, plan_md)

    print(baseline_csv)
    print(six_csv)
    print(plan_md)


if __name__ == "__main__":
    main()
