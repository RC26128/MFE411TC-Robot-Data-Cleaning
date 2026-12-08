"""Evidence figures for automated candidate review."""

from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _evenly_spaced_indices(length: int, count: int = 9) -> list[int]:
    return np.linspace(0, length - 1, count).round().astype(int).tolist()


def save_contact_sheet(
    episode_path: Path,
    frame_metrics_path: Path,
    output_path: Path,
) -> None:
    """Save a selected-frame contact sheet with anomaly locations marked."""
    with np.load(frame_metrics_path) as metrics:
        position_peak = int(np.argmax(metrics["position_step"])) + 1
        rotation_peak = int(np.argmax(metrics["rotation_step"])) + 1
        gripper_peak = int(np.argmax(metrics["gripper_step"])) + 1
        image_peak = int(np.argmax(metrics["image_difference"])) + 1

    with h5py.File(episode_path, "r") as handle:
        images = handle["observations/images/front"]
        length = len(images)
        selected = sorted(
            set(
                _evenly_spaced_indices(length)
                + [
                    max(0, min(length - 1, peak + offset))
                    for peak in (position_peak, rotation_peak, gripper_peak, image_peak)
                    for offset in (-2, 0, 2)
                ]
            )
        )
        selected = selected[:20]
        frames = [images[index].copy() for index in selected]

    tile = 224
    label_height = 24
    columns = 5
    rows = int(np.ceil(len(selected) / columns))
    canvas = Image.new("RGB", (columns * tile, rows * (tile + label_height)), "white")
    draw = ImageDraw.Draw(canvas)
    for cell, (frame_index, frame) in enumerate(zip(selected, frames, strict=True)):
        row, column = divmod(cell, columns)
        x, y = column * tile, row * (tile + label_height)
        canvas.paste(Image.fromarray(frame), (x, y + label_height))
        draw.text((x + 6, y + 5), f"frame {frame_index}", fill="black")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def save_trajectory_plot(
    frame_metrics_path: Path,
    output_path: Path,
    title: str,
) -> None:
    """Plot the indicators that drive episode triage."""
    with np.load(frame_metrics_path) as metrics:
        frames = np.arange(len(metrics["position_step"])) + 1
        fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
        series = [
            ("position_step", "Position step", "#0B6E99"),
            ("rotation_step", "Rotation step", "#D1495B"),
            ("gripper_step", "Gripper step", "#6B4C9A"),
            ("image_difference", "Image difference", "#2A9D8F"),
        ]
        for axis, (key, label, color) in zip(axes, series, strict=True):
            axis.plot(frames, metrics[key], color=color, linewidth=0.9)
            axis.set_ylabel(label)
            axis.grid(alpha=0.2)
        axes[-1].set_xlabel("Transition ending at frame (zero-based destinations)")
        axes[0].set_title(title)
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
