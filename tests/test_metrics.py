from __future__ import annotations

import numpy as np

from src.metrics import longest_true_run, trajectory_series


def test_trajectory_series_separates_position_rotation_and_gripper() -> None:
    qpos = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.3, 0.4, 0.0, 0.2, 0.0, 0.0, 0.5],
            [0.3, 0.4, 0.0, 0.2, 0.0, 0.0, 0.0],
        ]
    )

    result = trajectory_series(qpos)

    np.testing.assert_allclose(result["position_step"], [0.5, 0.0])
    np.testing.assert_allclose(result["rotation_step"], [0.2, 0.0])
    np.testing.assert_allclose(result["gripper_step"], [0.5, 0.5])
    assert int(result["gripper_switches"][0]) == 1


def test_longest_true_run() -> None:
    assert longest_true_run(np.array([0, 1, 1, 1, 0, 1], dtype=np.uint8)) == 3
    assert longest_true_run(np.zeros(5, dtype=np.uint8)) == 0

