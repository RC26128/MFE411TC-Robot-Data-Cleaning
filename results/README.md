# Sanitized Result Summary

These files contain episode-level indicators and review decisions only. They do not contain HDF5 recordings, camera frames or model artefacts that could reconstruct the restricted source data.

- `review_summary.json` reports the before/after counts and thresholds.
- `review_thresholds.csv` lists the screening thresholds used by the run.
- `episode_review.csv` provides one row per episode, including the issue type, zero-based frame range, decision and evidence-based reason.

The verified run retained all 248 readable episodes because no candidate showed sufficient evidence of a recording defect or task failure. The `abnormal/` directory is therefore empty in the local data deliverable.
