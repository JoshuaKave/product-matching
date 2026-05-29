"""Input/output helpers for the matching pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_raw_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, low_memory=False)


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def write_matches(matches: pd.DataFrame, output_path: str | Path) -> None:
    ensure_parent(output_path)
    matches[["item_id_A", "item_id_B"]].to_csv(output_path, index=False)


def write_debug(debug: pd.DataFrame, output_path: str | Path) -> None:
    ensure_parent(output_path)
    debug.to_csv(output_path, index=False)

