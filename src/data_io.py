"""HDF5 discovery, validation and source-integrity helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np


QPOS_PATH = "observations/qpos"
ACTION_PATH = "action"
IMAGE_PATH = "observations/images/front"


def discover_episodes(data_dir: Path) -> list[Path]:
    """Return all episode files in stable filename order."""
    files = sorted(data_dir.glob("episode_*.hdf5"))
    if not files:
        raise FileNotFoundError(f"No episode_*.hdf5 files found in {data_dir}")
    return files


def source_sha256(path: Path) -> str:
    """Hash a source file in chunks for output-integrity validation."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_episode(
    path: Path,
    expected_state_dimension: int = 7,
    expected_action_dimension: int = 7,
    image_size: int = 224,
) -> tuple[dict[str, object], tuple[np.ndarray, np.ndarray, np.ndarray] | None]:
    """Read one episode and return structural evidence plus arrays when valid."""
    summary: dict[str, object] = {
        "episode_id": path.name,
        "source_bytes": path.stat().st_size,
        "readable": False,
        "structure_valid": False,
        "state_finite": False,
        "action_finite": False,
        "action_equals_state": False,
        "length_consistent": False,
        "read_error": "",
    }

    try:
        with h5py.File(path, "r") as handle:
            required = (QPOS_PATH, ACTION_PATH, IMAGE_PATH)
            missing = [name for name in required if name not in handle]
            if missing:
                summary["read_error"] = f"Missing datasets: {', '.join(missing)}"
                return summary, None

            qpos = handle[QPOS_PATH][:]
            action = handle[ACTION_PATH][:]
            images = handle[IMAGE_PATH][:]

        summary["readable"] = True
        summary["num_steps"] = int(qpos.shape[0])
        summary["state_shape"] = str(qpos.shape)
        summary["action_shape"] = str(action.shape)
        summary["image_shape"] = str(images.shape)
        summary["state_finite"] = bool(np.isfinite(qpos).all())
        summary["action_finite"] = bool(np.isfinite(action).all())
        summary["action_equals_state"] = bool(
            qpos.shape == action.shape and np.array_equal(qpos, action)
        )
        summary["length_consistent"] = bool(
            qpos.ndim == 2
            and action.ndim == 2
            and images.ndim == 4
            and qpos.shape[0] == action.shape[0] == images.shape[0]
            and qpos.shape[1] == expected_state_dimension
            and action.shape[1] == expected_action_dimension
            and images.shape[1:3] == (image_size, image_size)
            and images.shape[3] == 3
        )
        summary["structure_valid"] = bool(
            summary["readable"]
            and summary["state_finite"]
            and summary["action_finite"]
            and summary["action_equals_state"]
            and summary["length_consistent"]
        )
        if not summary["structure_valid"]:
            return summary, None
        return summary, (qpos, action, images)
    except Exception as exc:  # Keep the scan progressing and record the exact file.
        summary["read_error"] = f"{type(exc).__name__}: {exc}"
        return summary, None

