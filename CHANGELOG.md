# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Integrated the official FairFace 7-race ResNet-34 model via ONNX Runtime (`src/fairface_estimator.py`) as the default demographic attribute estimator (#39)
- Added `--estimator fairface|deepface` and `--fairface-model` CLI flags (with on-demand download and SHA-256 verification)
- Added reproducible FairFace vs DeepFace UTKFace benchmark notebook and Kaggle runner under `benchmarks/fairface_vs_deepface/`
- Preserved FairFace's raw `age_bracket` in CSV exports alongside softmax-weighted expected numeric `age` for dashboard compatibility

### Changed
- Set DeepFace detector backend default to `retinaface` (configurable from CLI)
- Added active confidence filtering (`--min-confidence`, default `0.9`) for face detections
- Added `--video-frame-step` documentation for configurable video-frame sampling
- Implemented automatic archive extraction during dataset traversal
- Updated documentation to emphasize dataset-level auditing, social robotics risk prevention, and the supporting role of backend selection
- Expanded automated tests for archive handling, FairFace ONNX estimation, CSV writing, visualization, and confidence filtering
- Dashboard charts show the share in percent next to every count (#37)
- The dashboard embeds BokehJS (inline resources), so it opens offline without a CDN
- Updated `tests/ground_truth_comparison.py` to support both FairFace and DeepFace CSV labels
- Removed unused `matplotlib` from `requirements.txt` and obsolete `dlib`/`cmake` setup from docs CI

### Fixed
- `analyze_video()` now converts string paths to `Path` before calling `.absolute()`
- `write_csv()` and `Visualizer` now create missing parent directories automatically and propagate I/O errors instead of failing silently
- `main.py` now catches `FileNotFoundError` from `Loader` cleanly instead of checking for string return values
- `Loader` now returns deterministically sorted file lists and extracts archives once per run instead of twice
- Corrected thesis degree reference in `README.md` from M.Sc. to M.Eng.
- Video frames are passed to DeepFace in BGR order; the BGR-to-RGB conversion in the video path swapped the colour channels
- Dashboard age-group labels now match the bins (`0-6`, `7-13`, ..., `70+`); ages of 100 and above are no longer dropped
- The dashboard is saved next to its CSV as `<csv-name>_dashboard.html` instead of a fixed `dashboard.html`, so runs no longer overwrite each other (#36)

## [0.2.0] - 2026-03-09

### Changed
- Switched face detection backend from OpenCV (Haar Cascade) to RetinaFace for higher accuracy
- Added confidence threshold filter (0.9) to eliminate false positive face detections

### Added
- Version dropdown support for documentation using mike
- CHANGELOG.md for tracking project changes

## [0.1.0] - 2025-12-01

### Added
- Initial release of DiversityLens
- Face detection and demographic estimation (age, gender, race) using DeepFace
- Support for image and video analysis
- CSV export of demographic results
- Interactive dashboard visualization using Bokeh
- MkDocs documentation with Material theme
- Archive auto-extraction during directory traversal
- Automated tests and coverage workflow
- Code quality enforcement with Ruff
