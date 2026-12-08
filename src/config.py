"""Configuration loading and path management."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load the JSON configuration without hard-coding a private data path."""
    config_path = Path(path) if path else PROJECT_ROOT / "config.json"
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_data_dir(data_dir: Path | str | None) -> Path:
    """Resolve the supplied dataset directory and fail with a clear message."""
    if data_dir is None:
        raise ValueError("Provide --data-dir pointing to the 02_hdf5_tcp folder.")
    path = Path(data_dir).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {path}")
    return path

