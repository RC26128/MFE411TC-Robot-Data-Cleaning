from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config
from src.pipeline import cohort_endpoint_scores, derive_thresholds


def test_project_root_is_repository_root() -> None:
    assert (PROJECT_ROOT / "config.json").exists()
    assert (PROJECT_ROOT / "src" / "pipeline.py").exists()


def test_thresholds_are_derived_from_config() -> None:
    config = load_config()
    rows = []
    for index in range(10):
        rows.append(
            {
                "max_position_step": 0.01 + index * 0.001,
                "max_rotation_step": 0.02 + index * 0.002,
                "max_gripper_step": 0.1 + index * 0.01,
                "max_image_difference": 1.0 + index * 0.1,
                "gripper_switches": 5 + index,
                "start_x": index,
                "start_y": index / 2,
                "start_z": index / 3,
                "end_x": index / 4,
                "end_y": index / 5,
                "end_z": index / 6,
            }
        )
    frame = cohort_endpoint_scores(pd.DataFrame(rows))
    thresholds = derive_thresholds(frame, config)

    assert thresholds["min_blur_score"] == 75.0
    assert thresholds["max_dark_fraction"] == 0.5
    assert np.isfinite(thresholds["max_position_step"])

