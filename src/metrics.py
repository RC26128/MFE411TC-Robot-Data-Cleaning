"""Trajectory and image indicators used for episode-level triage."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np


def _laplacian_variance(gray: np.ndarray) -> float:
    """Measure edge energy without assuming image physical units."""
    core = gray[1:-1, 1:-1]
    laplacian = (
        4.0 * core
        - gray[:-2, 1:-1]
        - gray[2:, 1:-1]
        - gray[1:-1, :-2]
        - gray[1:-1, 2:]
    )
    return float(np.var(laplacian))


def trajectory_series(qpos: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-step changes; values are treated as unrelated dimensions."""
    delta = np.diff(qpos, axis=0)
    position_step = np.linalg.norm(delta[:, :3], axis=1)
    rotation_step = np.linalg.norm(delta[:, 3:6], axis=1)
    gripper_step = np.abs(delta[:, 6])
    gripper_direction = np.sign(delta[:, 6])
    gripper_direction = gripper_direction[gripper_direction != 0]
    gripper_switches = (
        int(np.count_nonzero(np.diff(gripper_direction) != 0))
        if len(gripper_direction) > 1
        else 0
    )
    return {
        "position_step": position_step,
        "rotation_step": rotation_step,
        "gripper_step": gripper_step,
        "gripper_switches": np.asarray([gripper_switches], dtype=np.int32),
    }


def image_series(
    path: Path,
    num_steps: int,
    image_size: int,
    thumbnail_size: int,
) -> dict[str, np.ndarray]:
    """Stream images from HDF5 and retain only interpretable scalar metrics."""
    brightness = np.empty(num_steps, dtype=np.float32)
    contrast = np.empty(num_steps, dtype=np.float32)
    dark_fraction = np.empty(num_steps, dtype=np.float32)
    saturated_fraction = np.empty(num_steps, dtype=np.float32)
    blur_score = np.empty(num_steps, dtype=np.float32)
    thumbnails = np.empty(
        (num_steps, thumbnail_size, thumbnail_size), dtype=np.float32
    )

    pool = image_size // thumbnail_size
    if pool * thumbnail_size != image_size:
        raise ValueError("image_size must be divisible by thumbnail_size")

    with h5py.File(path, "r") as handle:
        images = handle["observations/images/front"]
        for index in range(num_steps):
            rgb = images[index]
            gray = (
                0.2126 * rgb[..., 0]
                + 0.7152 * rgb[..., 1]
                + 0.0722 * rgb[..., 2]
            ).astype(np.float32)
            brightness[index] = float(gray.mean())
            contrast[index] = float(gray.std())
            dark_fraction[index] = float(np.mean(gray < 10.0))
            saturated_fraction[index] = float(np.mean(gray > 245.0))
            blur_score[index] = _laplacian_variance(gray)
            thumbnails[index] = gray.reshape(
                thumbnail_size, pool, thumbnail_size, pool
            ).mean(axis=(1, 3))

    thumbnail_difference = np.abs(np.diff(thumbnails, axis=0)).mean(axis=(1, 2))
    exact_duplicate = np.all(np.isclose(np.diff(thumbnails, axis=0), 0.0), axis=(1, 2))
    return {
        "brightness": brightness,
        "contrast": contrast,
        "dark_fraction": dark_fraction,
        "saturated_fraction": saturated_fraction,
        "blur_score": blur_score,
        "image_difference": thumbnail_difference,
        "exact_duplicate": exact_duplicate.astype(np.uint8),
    }


def longest_true_run(values: np.ndarray) -> int:
    """Return the longest consecutive run of true values."""
    longest = current = 0
    for value in values:
        current = current + 1 if bool(value) else 0
        longest = max(longest, current)
    return int(longest)


def episode_summary(
    structure: dict[str, object],
    qpos: np.ndarray,
    trajectory: dict[str, np.ndarray],
    image: dict[str, np.ndarray],
) -> dict[str, object]:
    """Condense per-frame arrays into one auditable row per episode."""
    summary = dict(structure)
    pstep = trajectory["position_step"]
    rstep = trajectory["rotation_step"]
    gstep = trajectory["gripper_step"]
    summary.update(
        {
            "max_position_step": float(pstep.max()),
            "median_position_step": float(np.median(pstep)),
            "max_rotation_step": float(rstep.max()),
            "median_rotation_step": float(np.median(rstep)),
            "max_gripper_step": float(gstep.max()),
            "gripper_switches": int(trajectory["gripper_switches"][0]),
            "path_length": float(pstep.sum()),
            "start_x": float(qpos[0, 0]),
            "start_y": float(qpos[0, 1]),
            "start_z": float(qpos[0, 2]),
            "end_x": float(qpos[-1, 0]),
            "end_y": float(qpos[-1, 1]),
            "end_z": float(qpos[-1, 2]),
            "min_brightness": float(image["brightness"].min()),
            "median_brightness": float(np.median(image["brightness"])),
            "min_contrast": float(image["contrast"].min()),
            "median_contrast": float(np.median(image["contrast"])),
            "max_dark_fraction": float(image["dark_fraction"].max()),
            "max_saturated_fraction": float(image["saturated_fraction"].max()),
            "min_blur_score": float(image["blur_score"].min()),
            "median_blur_score": float(np.median(image["blur_score"])),
            "max_image_difference": float(image["image_difference"].max()),
            "median_image_difference": float(np.median(image["image_difference"])),
            "duplicate_pair_count": int(image["exact_duplicate"].sum()),
            "longest_duplicate_run": longest_true_run(image["exact_duplicate"]),
        }
    )
    return summary

