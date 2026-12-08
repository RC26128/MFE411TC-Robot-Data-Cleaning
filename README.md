# Robot Demonstration Data Cleaning

Reproducible, episode-level quality auditing for the MFE411TC Case 5 robot demonstration dataset. The workflow checks every HDF5 file, derives trajectory and camera indicators, supports manual candidate review, and exports unchanged retained or excluded files with SHA-256 verification.

## Verified result

- Readable source episodes: **248**
- Time steps audited: **86,799**
- Source size: **6,417,530,744 bytes**
- Missing source identifiers: **87, 201 and 202**
- Episodes flagged for review: **13**
- Episodes excluded after frame review: **0**
- Final local output: **248 clean episodes, 0 abnormal episodes**

All 248 source episodes passed schema, finite-value, action-state equality, sequence-length and image-quality checks. The 13 candidates contained fast manipulation, intentional gripper transitions, endpoint variation or an isolated rotation peak. None provided sufficient evidence for exclusion. The sanitized review evidence is under [`results/`](results/).

## Data protection

The HDF5 recordings and camera frames are restricted assessment data. This repository intentionally excludes:

- source `.hdf5` files;
- `submission/clean/` and `submission/abnormal/`;
- camera frames and contact sheets;
- credentials, private absolute paths and generated model artefacts.

The committed `results/episode_review.csv` contains only episode-level numeric indicators and written review decisions. It does not contain raw trajectories or images.

## Repository structure

```text
src/
  data_io.py       HDF5 validation and source hashing
  metrics.py       trajectory and image indicators
  pipeline.py      scan, review, figure and copy commands
  visuals.py       candidate evidence plots
  figures.py       report figures
  build_report.py  IEEE-template report builder
tests/             unit tests that do not require restricted data
results/           sanitized review outputs
.github/workflows/ automated syntax and test checks
config.json        threshold policy and recorded manual decisions
```

## Install

Use Python 3.11 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

## Run the complete workflow

`DATA_DIR` must point to the local `02_hdf5_tcp` directory containing the episode files:

```powershell
$env:DATA_DIR = "D:\path\to\02_hdf5_tcp"
python -m src.pipeline scan --data-dir $env:DATA_DIR
python -m src.pipeline review --data-dir $env:DATA_DIR
python -m src.pipeline figures --data-dir $env:DATA_DIR
python -m src.pipeline copy --data-dir $env:DATA_DIR
```

The stages must run in that order. `review` stops if an unreviewed candidate has no `manual_review` entry, preventing accidental approval. `copy` removes stale generated copies from the managed output folders before rebuilding them and verifies that every episode appears exactly once.

## Build the report

The report builder requires the supplied course template:

```powershell
python -m src.build_report `
  --template "C:\path\to\MFE411TC_Coursework_ReportFormat.docx" `
  --output "submission\MFE411TC_Report.docx" `
  --student-name "Your Name" `
  --student-id "Your ID" `
  --student-email "your.email@example.com" `
  --github-url "https://github.com/RC26128/MFE411TC-Robot-Data-Cleaning"
```

## Manual review policy

Automated detections are candidates, not abnormality labels. For each flagged episode:

1. Read its issue type and zero-based frame range in `episode_review.csv`.
2. Inspect the generated contact sheet and aligned signal plot.
3. Confirm the event against the original sequence.
4. Add a `retain` or `exclude` decision with evidence to `manual_review` in `config.json`.
5. Rerun `review` and `copy`.

Do not exclude an episode for length, path shape or novelty alone.

## Output validation

The pipeline writes the following local evidence under `outputs/`:

```text
episode_review.csv
integrity_report.csv
review_summary.json
review_thresholds.csv
metrics/
review_contact_sheets/
```

Every copied HDF5 file must have the same SHA-256 hash as its source. No episode may appear in both output folders.

## Tests

```powershell
python -m pytest
```

The test suite covers trajectory metrics, HDF5 schema validation, threshold derivation and repository path resolution. GitHub Actions runs the same checks on pushes and pull requests.

