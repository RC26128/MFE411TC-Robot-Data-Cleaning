"""Command-line pipeline for auditing and cleaning robot episodes."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, load_config, resolve_data_dir
from .data_io import audit_episode, discover_episodes, source_sha256
from .figures import generate_report_figures
from .metrics import episode_summary, image_series, trajectory_series
from .visuals import save_contact_sheet, save_trajectory_plot


def scan_dataset(data_dir: Path, config: dict) -> pd.DataFrame:
    """Inspect every episode and write derived per-episode and per-frame evidence."""
    metrics_dir = PROJECT_ROOT / "outputs" / "metrics"
    frame_dir = metrics_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    files = discover_episodes(data_dir)
    for ordinal, path in enumerate(files, start=1):
        structure, arrays = audit_episode(
            path,
            expected_state_dimension=config["expected_state_dimension"],
            expected_action_dimension=config["expected_action_dimension"],
            image_size=config["image_size"],
        )
        if arrays is None:
            rows.append(structure)
            print(f"[{ordinal:03d}/{len(files):03d}] invalid {path.name}")
            continue

        qpos, _action, _images = arrays
        trajectory = trajectory_series(qpos)
        image = image_series(
            path,
            num_steps=len(qpos),
            image_size=config["image_size"],
            thumbnail_size=config["thumbnail_size"],
        )
        rows.append(episode_summary(structure, qpos, trajectory, image))
        np.savez_compressed(
            frame_dir / f"{path.stem}_metrics.npz",
            **trajectory,
            **image,
        )
        print(f"[{ordinal:03d}/{len(files):03d}] audited {path.name}")

    frame = pd.DataFrame(rows).sort_values("episode_id").reset_index(drop=True)
    frame.to_csv(metrics_dir / "episode_metrics.csv", index=False)
    return frame


def cohort_endpoint_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare initial and final poses with robust cohort-relative distances."""
    result = frame.copy()
    for boundary in ("start", "end"):
        columns = [f"{boundary}_x", f"{boundary}_y", f"{boundary}_z"]
        values = result[columns].to_numpy(dtype=float)
        median = np.median(values, axis=0)
        mad = np.median(np.abs(values - median), axis=0)
        scale = 1.4826 * mad
        scale[scale < 1e-12] = values[:, scale < 1e-12].std(axis=0)
        z_values = np.abs(values - median) / scale
        result[f"{boundary}_robust_distance"] = np.linalg.norm(z_values, axis=1)
    return result


def derive_thresholds(frame: pd.DataFrame, config: dict) -> dict[str, float]:
    """Combine distribution-based cut-offs with explicit severe-quality floors."""
    quantile = float(config["candidate_policy"]["episode_quantile"])
    explicit = config["explicit_thresholds"]
    thresholds = {
        "max_position_step": float(frame["max_position_step"].quantile(quantile)),
        "max_rotation_step": float(frame["max_rotation_step"].quantile(quantile)),
        "max_gripper_step": float(frame["max_gripper_step"].quantile(quantile)),
        "max_image_difference": float(frame["max_image_difference"].quantile(quantile)),
        "min_gripper_switches": float(frame["gripper_switches"].quantile(quantile)),
        "maximum_start_robust_distance": float(
            frame["start_robust_distance"].quantile(quantile)
        ),
        "maximum_end_robust_distance": float(
            frame["end_robust_distance"].quantile(quantile)
        ),
        "min_blur_score": float(explicit["min_blur_score"]),
        "max_dark_fraction": float(explicit["max_dark_fraction"]),
        "max_saturated_fraction": float(explicit["max_saturated_fraction"]),
        "minimum_state_image_mismatch_frames": int(
            explicit["minimum_state_image_mismatch_frames"]
        ),
        "minimum_duplicate_run": int(
            config["candidate_policy"]["minimum_duplicate_run"]
        ),
        "minimum_quality_run": int(
            config["candidate_policy"]["minimum_quality_run"]
        ),
    }
    return thresholds


def _frame_index(value: int, length: int) -> int:
    return max(0, min(length - 1, int(value)))


def _run_length(mask: np.ndarray) -> int:
    longest = current = 0
    for value in mask:
        current = current + 1 if bool(value) else 0
        longest = max(longest, current)
    return int(longest)


def inspect_candidate(
    row: pd.Series,
    frame_metrics: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> tuple[list[str], list[str]]:
    """Return candidate issue types and zero-based frame/range evidence."""
    issues: list[str] = []
    ranges: list[str] = []
    length = int(row["num_steps"])
    pstep = frame_metrics["position_step"]
    rstep = frame_metrics["rotation_step"]
    gstep = frame_metrics["gripper_step"]
    image_diff = frame_metrics["image_difference"]

    def add_max(key: str, values: np.ndarray, issue: str) -> None:
        if float(row[key]) > thresholds[key]:
            start = _frame_index(int(np.argmax(values)), length)
            end = _frame_index(start + 1, length)
            issues.append(issue)
            ranges.append(f"{start}-{end}")

    add_max("max_position_step", pstep, "rapid_position_transition")
    add_max("max_rotation_step", rstep, "rapid_rotation_transition")
    add_max("max_gripper_step", gstep, "large_gripper_transition")
    add_max("max_image_difference", image_diff, "large_visual_transition")

    if row["gripper_switches"] > thresholds["min_gripper_switches"]:
        issues.append("frequent_gripper_reversals")

    if row["start_robust_distance"] > thresholds["maximum_start_robust_distance"]:
        issues.append("start_pose_outlier")
        ranges.append("0")
    if row["end_robust_distance"] > thresholds["maximum_end_robust_distance"]:
        issues.append("end_pose_outlier")
        ranges.append(str(length - 1))

    mismatch = (pstep > np.percentile(pstep, 85)) & (
        image_diff < np.percentile(image_diff, 20)
    )
    mismatch_count = int(mismatch.sum())
    if mismatch_count >= thresholds["minimum_state_image_mismatch_frames"]:
        issues.append("state_image_mismatch_candidate")
        indices = np.flatnonzero(mismatch)
        ranges.append(f"{int(indices.min())}-{int(indices.max())}")

    quality_flags = {
        "severe_blur": frame_metrics["blur_score"] < thresholds["min_blur_score"],
        "severe_darkness": frame_metrics["dark_fraction"]
        > thresholds["max_dark_fraction"],
        "severe_overexposure": frame_metrics["saturated_fraction"]
        > thresholds["max_saturated_fraction"],
    }
    for issue, mask in quality_flags.items():
        if _run_length(mask) >= thresholds["minimum_quality_run"]:
            issues.append(issue)
            indices = np.flatnonzero(mask)
            ranges.append(f"{int(indices.min())}-{int(indices.max())}")

    if row["longest_duplicate_run"] >= thresholds["minimum_duplicate_run"]:
        issues.append("repeated_frames")
        indices = np.flatnonzero(frame_metrics["exact_duplicate"])
        if len(indices):
            ranges.append(f"{int(indices.min())}-{int(indices.max())}")

    # Episode-level minima remain visible in the review table as audit evidence.
    if row["min_blur_score"] < thresholds["min_blur_score"] and "severe_blur" not in issues:
        issues.append("severe_blur")
    if row["max_dark_fraction"] > thresholds["max_dark_fraction"]:
        if "severe_darkness" not in issues:
            issues.append("severe_darkness")
    if row["max_saturated_fraction"] > thresholds["max_saturated_fraction"]:
        if "severe_overexposure" not in issues:
            issues.append("severe_overexposure")

    return issues, ranges


def review_dataset(data_dir: Path, config: dict) -> pd.DataFrame:
    """Audit candidates, apply recorded manual decisions and write deliverables."""
    metrics_path = PROJECT_ROOT / "outputs" / "metrics" / "episode_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError("Run the scan command before review.")
    frame = pd.read_csv(metrics_path)
    frame = cohort_endpoint_scores(frame)
    thresholds = derive_thresholds(frame, config)
    frame_dir = PROJECT_ROOT / "outputs" / "metrics" / "frames"
    manual = config.get("manual_review", {})

    review_rows: list[dict[str, object]] = []
    for _, row in frame.iterrows():
        episode_id = str(row["episode_id"])
        metrics_file = frame_dir / f"{Path(episode_id).stem}_metrics.npz"
        mismatch_frames = 0
        structure_valid = bool(row.get("structure_valid", False))
        if not structure_valid:
            issues = ["unreadable_or_invalid_structure"]
            ranges: list[str] = []
        elif metrics_file.exists():
            with np.load(metrics_file) as metrics:
                mismatch = (metrics["position_step"] > np.percentile(metrics["position_step"], 85)) & (
                    metrics["image_difference"] < np.percentile(metrics["image_difference"], 20)
                )
                mismatch_frames = int(mismatch.sum())
                issues, ranges = inspect_candidate(row, dict(metrics), thresholds)
        else:
            issues, ranges = (["unreadable_or_invalid_structure"], [])

        manually_reviewed = episode_id in manual
        if manually_reviewed:
            decision = manual[episode_id]["decision"]
            reason = manual[episode_id]["reason"]
        elif "unreadable_or_invalid_structure" in issues:
            decision = "exclude"
            reason = (
                "The source could not be read or did not match the expected HDF5 schema. "
                "It is excluded from training use and retained only in the abnormal folder for audit."
            )
        elif issues:
            raise ValueError(
                f"Unreviewed candidate {episode_id}: add an explicit manual_review entry "
                f"for {', '.join(issues)}."
            )
        else:
            decision = "retain"
            reason = (
                "No indicator exceeded its review threshold. Shape/length consistency, "
                "finite values, image quality and source integrity checks passed."
            )

        review_rows.append(
            {
                "episode_id": episode_id,
                "num_steps": int(row.get("num_steps", 0) or 0),
                "structure_valid": structure_valid,
                "frame_index_base": int(config["frame_index_base"]),
                "flagged": "TRUE" if issues else "FALSE",
                "issue_type": ";".join(issues) if issues else "none",
                "frame_range": ";".join(ranges),
                "decision": decision,
                "reason": reason,
                "max_position_step": float(row.get("max_position_step", np.nan)),
                "max_rotation_step": float(row.get("max_rotation_step", np.nan)),
                "max_gripper_step": float(row.get("max_gripper_step", np.nan)),
                "gripper_switches": int(row.get("gripper_switches", 0) or 0),
                "min_blur_score": float(row.get("min_blur_score", np.nan)),
                "max_dark_fraction": float(row.get("max_dark_fraction", np.nan)),
                "max_saturated_fraction": float(row.get("max_saturated_fraction", np.nan)),
                "max_image_difference": float(row.get("max_image_difference", np.nan)),
                "duplicate_pair_count": int(row.get("duplicate_pair_count", 0) or 0),
                "start_robust_distance": float(row.get("start_robust_distance", np.nan)),
                "end_robust_distance": float(row.get("end_robust_distance", np.nan)),
                "state_image_mismatch_frames": mismatch_frames,
            }
        )

    review = pd.DataFrame(review_rows).sort_values("episode_id").reset_index(drop=True)
    output_dir = PROJECT_ROOT / "outputs"
    submission_dir = PROJECT_ROOT / "submission"
    output_dir.mkdir(parents=True, exist_ok=True)
    submission_dir.mkdir(parents=True, exist_ok=True)
    review.to_csv(output_dir / "episode_review.csv", index=False)
    review.to_csv(submission_dir / "episode_review.csv", index=False)
    pd.DataFrame(
        [{"metric": key, "threshold": value} for key, value in thresholds.items()]
    ).to_csv(output_dir / "review_thresholds.csv", index=False)
    summary = {
        "source_episodes": int(len(review)),
        "retained_episodes": int((review["decision"] == "retain").sum()),
        "excluded_episodes": int((review["decision"] == "exclude").sum()),
        "flagged_episodes": int((review["flagged"] == "TRUE").sum()),
        "retained_steps": int(
            review.loc[review["decision"] == "retain", "num_steps"].sum()
        ),
        "excluded_steps": int(
            review.loc[review["decision"] == "exclude", "num_steps"].sum()
        ),
        "thresholds": thresholds,
    }
    with (output_dir / "review_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    review_sheet_dir = output_dir / "review_contact_sheets"
    for _, row in review[review["flagged"] == True].iterrows():  # noqa: E712
        episode_id = str(row["episode_id"])
        episode_stem = Path(episode_id).stem
        save_contact_sheet(
            data_dir / episode_id,
            frame_dir / f"{episode_stem}_metrics.npz",
            review_sheet_dir / f"{episode_stem}_frames.png",
        )
        save_trajectory_plot(
            frame_dir / f"{episode_stem}_metrics.npz",
            review_sheet_dir / f"{episode_stem}_signals.png",
            f"{episode_stem} indicators",
        )
    print(json.dumps(summary, indent=2))
    return review


def copy_dataset(data_dir: Path) -> pd.DataFrame:
    """Copy each source file once and verify byte-for-byte output integrity."""
    submission_dir = PROJECT_ROOT / "submission"
    review_path = submission_dir / "episode_review.csv"
    if not review_path.exists():
        raise FileNotFoundError("Run the review command before copy.")
    review = pd.read_csv(review_path)
    source_files = {path.name: path for path in discover_episodes(data_dir)}
    review_ids = set(review["episode_id"].astype(str))
    source_ids = set(source_files)
    if review_ids != source_ids:
        raise ValueError(
            f"Review/source mismatch. Missing review: {sorted(source_ids - review_ids)}; "
            f"missing source: {sorted(review_ids - source_ids)}"
        )

    clean_dir = submission_dir / "clean"
    abnormal_dir = submission_dir / "abnormal"
    for directory in (clean_dir, abnormal_dir):
        directory.mkdir(parents=True, exist_ok=True)

    decisions = set(review["decision"].astype(str))
    if not decisions.issubset({"retain", "exclude"}):
        raise ValueError(f"Unsupported decisions: {sorted(decisions - {'retain', 'exclude'})}")

    planned_directories: dict[str, Path] = {}
    for _, row in review.iterrows():
        episode_id = str(row["episode_id"])
        planned_directories[episode_id] = (
            clean_dir if row["decision"] == "retain" else abnormal_dir
        )

    # Remove stale generated copies if an episode was reclassified on a later run.
    for directory in (clean_dir, abnormal_dir):
        for existing in directory.glob("episode_*.hdf5"):
            if planned_directories.get(existing.name) != directory:
                existing.unlink()

    integrity_rows: list[dict[str, object]] = []
    for _, row in review.iterrows():
        episode_id = str(row["episode_id"])
        source = source_files[episode_id]
        destination_dir = planned_directories[episode_id]
        destination = destination_dir / episode_id
        shutil.copy2(source, destination)
        source_hash = source_sha256(source)
        destination_hash = source_sha256(destination)
        integrity_rows.append(
            {
                "episode_id": episode_id,
                "decision": row["decision"],
                "source_bytes": source.stat().st_size,
                "output_bytes": destination.stat().st_size,
                "source_sha256": source_hash,
                "output_sha256": destination_hash,
                "identical": source_hash == destination_hash,
            }
        )
    integrity = pd.DataFrame(integrity_rows)
    integrity.to_csv(PROJECT_ROOT / "outputs" / "integrity_report.csv", index=False)
    if not integrity["identical"].all():
        raise RuntimeError("One or more copied files differ from their source.")
    clean_names = {path.name for path in clean_dir.glob("episode_*.hdf5")}
    abnormal_names = {path.name for path in abnormal_dir.glob("episode_*.hdf5")}
    if clean_names & abnormal_names:
        raise RuntimeError("An episode appears in both clean and abnormal.")
    if clean_names | abnormal_names != source_ids:
        raise RuntimeError("Output folders do not account for every source episode exactly once.")
    print(
        f"Copied {len(integrity)} files; "
        f"{int((integrity['decision'] == 'retain').sum())} clean and "
        f"{int((integrity['decision'] == 'exclude').sum())} abnormal."
    )
    return integrity


def make_figures(data_dir: Path) -> None:
    """Create final report and presentation exhibits from audited data."""
    metrics_path = PROJECT_ROOT / "outputs" / "metrics" / "episode_metrics.csv"
    review_path = PROJECT_ROOT / "outputs" / "episode_review.csv"
    if not metrics_path.exists() or not review_path.exists():
        raise FileNotFoundError("Run scan and review before figures.")
    metrics = pd.read_csv(metrics_path)
    review = pd.read_csv(review_path)
    generate_report_figures(
        data_dir,
        metrics,
        review,
        PROJECT_ROOT / "submission" / "figures",
    )
    print("Report figures written to submission/figures.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("scan", "review", "figures", "copy"),
        help="scan derives indicators; review applies thresholds; figures and copy export deliverables.",
    )
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.json")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    data_dir = resolve_data_dir(args.data_dir)
    if args.command == "scan":
        frame = scan_dataset(data_dir, config)
        valid = frame[frame["structure_valid"] == True]  # noqa: E712
        print(
            f"Scanned {len(frame)} files: {len(valid)} valid, "
            f"{len(frame) - len(valid)} invalid."
        )
    elif args.command == "review":
        review_dataset(data_dir, config)
    elif args.command == "figures":
        make_figures(data_dir)
    elif args.command == "copy":
        copy_dataset(data_dir)


if __name__ == "__main__":
    main()
