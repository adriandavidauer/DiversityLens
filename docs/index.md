# DiversityLens

DiversityLens is an automated command-line tool for auditing the demographic composition of large-scale image and video datasets before they are used in downstream AI systems.

## Overview

Modern computer vision and human-robot interaction systems often rely on large datasets of human faces. When these datasets contain hidden demographic imbalances, the resulting models may perform unevenly across groups, reproduce narrow assumptions about who is represented, or fail in ways that are only discovered after deployment. This is especially important for social robotics, where perception systems can influence how a robot detects, interprets, and responds to people in shared environments.

DiversityLens addresses this risk at the dataset stage. Its goal is not to prove that a model is fair after training, but to help researchers and developers inspect a dataset early enough to improve it, document its limitations, or decide that it is not suitable for a given use case. The tool provides an end-to-end auditing pipeline that:

1. **Scans** a dataset directory for all supported image, video, and archive files
2. **Detects** faces using a configurable DeepFace detector backend (RetinaFace by default)
3. **Estimates** age, gender, and race attributes using FairFace ResNet-34 via ONNX Runtime (or legacy DeepFace VGG-Face)
4. **Exports** structured results to CSV and **visualizes** demographic distributions in a self-contained HTML dashboard

## Estimator and Backend Role

DiversityLens separates face detection from demographic attribute estimation:

- **Attribute estimator (`--estimator`):** Defaults to **FairFace** (ResNet-34 7-race model, executed via ONNX Runtime to avoid TensorFlow/PyTorch conflicts). FairFace substantially outperformed DeepFace's VGG-Face models on UTKFace (`n = 23,705`), raising gender accuracy from 79.1% to 94.7% and cutting age MAE from 12.66 to 5.06 years. Legacy DeepFace estimation remains available via `--estimator deepface`.
- **Detector backend (`--detector-backend`):** Defaults to **RetinaFace** with 25% bounding-box padding for FairFace (matching FairFace's `padding=0.25` training crops). Other DeepFace detector backends (`opencv`, `mtcnn`, `ssd`, `skip`) remain selectable when runtime constraints require them.

## Quick Start

```bash
pip install diversitylens
diversitylens --path /path/to/dataset --output results/results.csv
```

## CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--path` | `tests/data` | Path to the dataset directory |
| `--output` | `Demographic_Results.csv` | Path to the output CSV file (parent directories are created automatically) |
| `--estimator` | `fairface` | Attribute estimator: `fairface` (ONNX ResNet-34) or `deepface` (legacy VGG-Face) |
| `--fairface-model` | `None` | Optional local path to a FairFace `.onnx` file (auto-downloaded and SHA-256 verified if omitted) |
| `--detector-backend` | `retinaface` | DeepFace detector backend (e.g. `retinaface`, `opencv`, `mtcnn`, `skip`) |
| `--min-confidence` | `0.9` | Minimum face confidence for keeping detections (`0` disables filtering) |
| `--video-frame-step` | `1` | Analyze every n-th video frame (`1` analyzes all frames) |

## Supported Formats

**Images:** `.jpg`, `.jpeg`, `.png`

**Videos:** `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`

**Archives (auto-extracted):** `.zip`, `.tar`, `.tar.gz`, `.tgz`, `.tar.bz2`, `.tar.xz`
