from __future__ import annotations

import h5py
import numpy as np

from src.data_io import audit_episode


def test_audit_episode_accepts_expected_schema(tmp_path) -> None:
    path = tmp_path / "episode_000001.hdf5"
    qpos = np.arange(21, dtype=np.float32).reshape(3, 7) / 100.0
    images = np.zeros((3, 224, 224, 3), dtype=np.uint8)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("observations/qpos", data=qpos)
        handle.create_dataset("action", data=qpos)
        handle.create_dataset("observations/images/front", data=images)

    summary, arrays = audit_episode(path)

    assert summary["structure_valid"] is True
    assert summary["num_steps"] == 3
    assert arrays is not None


def test_audit_episode_records_missing_database(tmp_path) -> None:
    path = tmp_path / "episode_000002.hdf5"
    with h5py.File(path, "w"):
        pass

    summary, arrays = audit_episode(path)

    assert summary["readable"] is False
    assert "Missing datasets" in summary["read_error"]
    assert arrays is None

