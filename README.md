# Kapton-Multiscale-Simulation

Repository-ready package for the study:

**Engineering Assessment of AO-Induced Equivalent Erosion Defects on the Impact Failure of Pre-Damaged Kapton Films**

## What this package contains

This package is organized for data/code availability and reviewer-level reproducibility.

It includes:

- Monte Carlo AO erosion simulation code, configuration files, and processed outputs.
- MD tensile post-processing code and extracted degradation tables.
- LS-DYNA case-package exporter, mapping scripts, and keyword fragments.
- Processed LS-DYNA comparison tables and manuscript-ready figures.
- Threshold-scan LS-DYNA keyword decks for the main lambda study.

## What is intentionally excluded

Large solver-generated binary files are not included here, including:

- `d3plot*`
- `d3dump*`
- raw LAMMPS trajectory dumps
- repeated temporary logs

The goal is to keep the repository lightweight while preserving the files needed to understand, reproduce, and audit the published trends.

## Recommended repository link

If you publish this package under your GitHub account, the recommended repository name is:

`https://github.com/hcczs/Kapton-Multiscale-Simulation`

## Main folders

- `space_environment_coupling/`: primary Python project for MC, MD, and LS-DYNA packaging.
- `lsdyna_threshold_scan/`: lambda-threshold LS-DYNA input decks and summary tables.
- `manuscript_support/`: selected manuscript-facing tables, figures, and availability notes.

## Suggested citation note

The processed data, scripts, and LS-DYNA/LAMMPS input files supporting this work should be cited together with the associated manuscript.
