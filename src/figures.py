"""Generate polished figures used in the coursework report and slides."""

from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {
    "navy": "#17324D",
    "blue": "#0B6E99",
    "teal": "#2A9D8F",
    "orange": "#E9A23B",
    "red": "#D1495B",
    "gray": "#6C757D",
}


def frame_strip(
    episode_path: Path,
    frame_indices: list[int],
    output_path: Path,
    columns: int = 4,
) -> None:
    """Write a labelled image sequence as a compact report exhibit."""
    with h5py.File(episode_path, "r") as handle:
        images = handle["observations/images/front"]
        frames = [images[index].copy() for index in frame_indices]

    tile = 224
    label_height = 23
    rows = int(np.ceil(len(frames) / columns))
    canvas = Image.new("RGB", (columns * tile, rows * (tile + label_height)), "white")
    draw = ImageDraw.Draw(canvas)
    for cell, (index, frame) in enumerate(zip(frame_indices, frames, strict=True)):
        row, column = divmod(cell, columns)
        x, y = column * tile, row * (tile + label_height)
        canvas.paste(Image.fromarray(frame), (x, y + label_height))
        draw.text((x + 5, y + 4), f"frame {index}", fill="black")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def save_dataset_overview(metrics: pd.DataFrame, output_path: Path) -> None:
    """Show episode length and quality distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5))
    axes[0].hist(
        metrics["num_steps"],
        bins=np.arange(300, 426, 10),
        color=COLORS["blue"],
        edgecolor="white",
    )
    axes[0].axvline(
        metrics["num_steps"].median(),
        color=COLORS["orange"],
        linewidth=2,
        label=f"Median = {metrics['num_steps'].median():.0f}",
    )
    axes[0].set(title="Episode length", xlabel="Time steps", ylabel="Episodes")
    axes[0].legend(frameon=False)

    axes[1].scatter(
        metrics["median_blur_score"],
        metrics["median_image_difference"],
        s=18,
        alpha=0.7,
        color=COLORS["teal"],
    )
    axes[1].set(
        title="Visual quality and motion",
        xlabel="Median sharpness score",
        ylabel="Median image difference",
    )
    for axis in axes:
        axis.grid(alpha=0.18)
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_candidate_scatter(review: pd.DataFrame, output_path: Path) -> None:
    """Plot episode-level trajectory candidates against the cohort."""
    flagged = review["flagged"].astype(bool)
    fig, axis = plt.subplots(figsize=(6.2, 4.1))
    axis.scatter(
        review.loc[~flagged, "max_position_step"],
        review.loc[~flagged, "max_rotation_step"],
        s=22,
        color=COLORS["gray"],
        alpha=0.55,
        label="Not flagged",
    )
    axis.scatter(
        review.loc[flagged, "max_position_step"],
        review.loc[flagged, "max_rotation_step"],
        s=45,
        color=COLORS["red"],
        edgecolor="white",
        linewidth=0.7,
        label="Flagged candidate",
    )
    for _, row in review[flagged].iterrows():
        episode_number = row["episode_id"].replace("episode_", "").replace(".hdf5", "")
        axis.annotate(
            episode_number,
            (row["max_position_step"], row["max_rotation_step"]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=6,
        )
    axis.set(
        xlabel="Maximum position change per step",
        ylabel="Maximum rotation change per step",
    )
    axis.grid(alpha=0.18)
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _load_position(path: Path) -> np.ndarray:
    """Load only the seven-dimensional state array needed by trajectory figures."""
    with h5py.File(path, "r") as handle:
        return handle["observations/qpos"][:, :3].astype(np.float64)


def save_trajectory_paths(
    data_dir: Path,
    review: pd.DataFrame,
    output_path: Path,
) -> None:
    """Show cohort path geometry and selected vertical trajectories.

    The left panel translates every path to a common start point so that shape,
    rather than starting pose, can be compared. The right panel keeps the
    recorded vertical coordinate and adds time context. These views make
    candidate files visibly inspectable without implying that a different path
    is automatically abnormal.
    """
    flagged = review["flagged"].astype(str).str.upper().eq("TRUE")
    flagged_ids = set(review.loc[flagged, "episode_id"])
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7))

    normal_drawn = False
    flagged_drawn = False
    selected: dict[str, np.ndarray] = {}
    highlights = {
        "episode_000000.hdf5": COLORS["gray"],
        "episode_000080.hdf5": COLORS["orange"],
        "episode_000247.hdf5": COLORS["red"],
    }
    for episode_id in review["episode_id"]:
        path = _load_position(data_dir / episode_id)
        normalized = path - path[0]
        is_flagged = episode_id in flagged_ids
        axes[0].plot(
            normalized[:, 0],
            normalized[:, 1],
            color=COLORS["orange"] if is_flagged else "#AEB7C0",
            linewidth=1.25 if is_flagged else 0.55,
            alpha=0.75 if is_flagged else 0.35,
        )
        normal_drawn = normal_drawn or not is_flagged
        flagged_drawn = flagged_drawn or is_flagged
        if episode_id in highlights:
            selected[episode_id] = path

    axes[0].set(
        title="All trajectories, translated to a common start",
        xlabel="Relative X",
        ylabel="Relative Y",
    )
    axes[0].grid(alpha=0.18)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].spines[["top", "right"]].set_visible(False)
    handles = []
    if normal_drawn:
        handles.append(
            plt.Line2D([], [], color="#AEB7C0", linewidth=1.0, label="Not flagged")
        )
    if flagged_drawn:
        handles.append(
            plt.Line2D([], [], color=COLORS["orange"], linewidth=1.6, label="Flagged")
        )
    axes[0].legend(handles=handles, frameon=False, loc="best")

    for episode_id in ("episode_000000.hdf5", "episode_000080.hdf5", "episode_000247.hdf5"):
        path = selected.get(episode_id)
        if path is None:
            continue
        progress = np.linspace(0.0, 1.0, len(path))
        label = Path(episode_id).stem.replace("episode_", "")
        axes[1].plot(
            progress,
            path[:, 2],
            color=highlights[episode_id],
            linewidth=1.8,
            label=label,
        )
        axes[1].scatter(
            progress[[0, -1]],
            path[[0, -1], 2],
            color=highlights[episode_id],
            s=18,
            zorder=3,
        )
    axes[1].set(
        title="Selected vertical paths",
        xlabel="Normalised episode progress",
        ylabel="Recorded Z coordinate",
    )
    axes[1].grid(alpha=0.18)
    axes[1].legend(title="Episode", frameon=False, loc="best")
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_episode_signals(
    episode_stem: str,
    output_path: Path,
    window: tuple[int, int] | None = None,
) -> None:
    """Plot the four principal temporal indicators for one episode."""
    metrics_path = (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "metrics"
        / "frames"
        / f"{episode_stem}_metrics.npz"
    )
    with np.load(metrics_path) as metrics:
        frames = np.arange(len(metrics["position_step"]))
        mask = np.ones(len(frames), dtype=bool)
        if window:
            mask = (frames >= window[0]) & (frames <= window[1])
        fig, axes = plt.subplots(4, 1, figsize=(7.2, 5.2), sharex=True)
        series = [
            ("position_step", "Position", COLORS["blue"]),
            ("rotation_step", "Rotation", COLORS["red"]),
            ("gripper_step", "Gripper", "#6B4C9A"),
            ("image_difference", "Image", COLORS["teal"]),
        ]
        for axis, (key, label, color) in zip(axes, series, strict=True):
            axis.plot(frames[mask], metrics[key][mask], color=color, linewidth=1.1)
            axis.set_ylabel(label)
            axis.grid(alpha=0.18)
            axis.spines[["top", "right"]].set_visible(False)
        axes[-1].set_xlabel("Transition destination frame (zero-based)")
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=220, bbox_inches="tight")
        plt.close(fig)


def generate_report_figures(
    data_dir: Path,
    metrics: pd.DataFrame,
    review: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Create the exhibits referenced by the written report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    save_dataset_overview(metrics, output_dir / "fig_dataset_overview.png")
    save_candidate_scatter(review, output_dir / "fig_candidate_scatter.png")
    save_trajectory_paths(data_dir, review, output_dir / "fig_trajectory_paths.png")
    frame_strip(
        data_dir / "episode_000080.hdf5",
        [214, 220, 224, 225, 226, 240],
        output_dir / "fig_rapid_transition.png",
        columns=3,
    )
    frame_strip(
        data_dir / "episode_000247.hdf5",
        [132, 140, 143, 144, 146, 160],
        output_dir / "fig_borderline_rotation.png",
        columns=3,
    )
    save_episode_signals(
        "episode_000247", output_dir / "fig_borderline_signals.png", window=(120, 175)
    )
