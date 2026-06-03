"""I/O helper functions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as a Path."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    import yaml

    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_dataframe(df: pd.DataFrame, path: str | Path) -> Path:
    """Save a DataFrame as CSV with index disabled."""
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=False)
    return path


def resolve_repo_root(start: str | Path) -> Path:
    """Resolve the repository root from a script or file path."""
    start_path = Path(start).resolve()
    if start_path.is_file():
        start_path = start_path.parent
    for candidate in [start_path, *start_path.parents]:
        if (candidate / "requirements.txt").exists() and (candidate / "src").exists():
            return candidate
    raise FileNotFoundError("Could not locate repository root.")
