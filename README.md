# DiversityLens

DiversityLens is a command-line auditing tool for inspecting demographic patterns in face image and video datasets before they are used in AI training, evaluation, or social robotics research.

The tool scans a dataset directory, detects faces (RetinaFace by default), estimates demographic attributes with FairFace (ResNet-34 via ONNX Runtime, or optionally DeepFace's legacy VGG-Face estimator), exports structured results to CSV, and generates an interactive HTML dashboard of the observed distributions.

## Motivation

Datasets used in computer vision and social robotics can contain hidden demographic imbalances. If these imbalances are not inspected early, downstream systems may perform unevenly across different groups or reproduce narrow assumptions about who is represented in the data.

DiversityLens supports dataset-level auditing before training or evaluation. Its purpose is not to certify that a model is fair, but to help researchers identify representation patterns, document dataset limitations, and make better decisions about data collection or dataset suitability.

## Features

- Scans directories for supported image, video, and archive files
- Estimates age, gender, and race attributes using **FairFace ResNet-34 via ONNX Runtime** by default (or legacy **DeepFace** via `--estimator deepface`)
- Supports configurable DeepFace detector backends (`retinaface`, `opencv`, `mtcnn`, `ssd`, `skip`)
- Filters detections by configurable confidence threshold (`--min-confidence`)
- Exports demographic analysis results to CSV (including FairFace's raw `age_bracket` alongside expected numeric `age`)
- Generates a self-contained interactive HTML dashboard using Bokeh
- Includes automated tests and MkDocs-based project documentation

## Why FairFace + ONNX Runtime

On the full deduplicated UTKFace benchmark (`n = 23,705` pre-cropped faces, evaluated with `detector_backend="skip"`), replacing DeepFace's VGG-Face attribute models with the official FairFace 7-race ResNet-34 model improved every attribute while running 3.8x faster on GPU:

| Attribute | Metric | DeepFace (VGG-Face) | FairFace (ResNet-34) |
|-----------|--------|--------------------:|---------------------:|
| Gender | Overall accuracy | 79.1% | **94.7%** |
| Gender | Worst `gender x race` subgroup | 40.0% (`Female \| black`) | **90.1%** (`Female \| asian`) |
| Age | Exact 9-bin / within +-1 bin | 29.7% / 64.0% | **58.8% / 93.8%** |
| Age | Exact existing 11-bin / MAE | 21.4% / 12.66 yr | **49.9% / 5.06 yr** |
| Race | 5-class overall / macro accuracy | 73.7% / 68.6% | **75.4% / 72.2%** |

FairFace is executed through **ONNX Runtime** rather than PyTorch so DiversityLens does not have to mix TensorFlow (used by RetinaFace/DeepFace) and PyTorch in the same environment. Numerical parity between the official PyTorch checkpoint (`res34_fair_align_multi_7_20190809.pt`) and the ONNX export was verified on 64 UTKFace faces (max absolute logit difference `9.54e-6`, 100% label agreement).

Weights are downloaded on demand on first run and verified against a pinned SHA-256 checksum (or loaded locally via `--fairface-model` / `DIVERSITYLENS_FAIRFACE_MODEL` for offline cluster runs).

## Installation

Clone the repository and install the project dependencies:

```bash
git clone https://github.com/adriandavidauer/DiversityLens.git
cd DiversityLens
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Usage

Run DiversityLens on a dataset directory:

```bash
diversitylens --path /path/to/dataset --output results/Demographic_Results.csv
```

The command can also be run directly from the source module:

```bash
python -m src.main --path /path/to/dataset --output results/Demographic_Results.csv
```

Common options:

```bash
diversitylens \
  --path /path/to/dataset \
  --output results/Demographic_Results.csv \
  --estimator fairface \
  --detector-backend retinaface \
  --min-confidence 0.9 \
  --video-frame-step 1
```

To use a local ONNX model file on an offline cluster node or fall back to the legacy DeepFace estimator:

```bash
diversitylens --path /path/to/dataset --fairface-model /path/to/fairface.onnx
diversitylens --path /path/to/dataset --estimator deepface
```

## Supported Formats

- Images: `.jpg`, `.jpeg`, `.png`
- Videos: `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`
- Archives: `.zip`, `.tar`, `.tar.gz`, `.tgz`, `.tar.bz2`, `.tar.xz`

## Project Structure

```text
DiversityLens/
|-- src/                  # Core implementation
|-- tests/                # Unit tests and UTKFace comparison script
|-- benchmarks/           # Reproducible FairFace vs DeepFace benchmark notebook
|-- docs/                 # MkDocs documentation
|-- pyproject.toml        # Project metadata and packaging config
|-- requirements.txt      # Runtime dependencies
|-- requirements_doc.txt  # Documentation dependencies
|-- mkdocs.yml            # Documentation configuration
```

## Documentation

The documentation is built with MkDocs:

```bash
pip install -r requirements_doc.txt
mkdocs serve
```

## Testing

Run the test suite with:

```bash
pytest
```

## Ethical Note

DiversityLens uses automated demographic estimation and should be treated as an auditing aid rather than a source of ground-truth identity labels. The resulting estimates are approximate, model-dependent, and should be interpreted carefully, especially when used in research involving human subjects or socially sensitive categories.

## Authors & Acknowledgments

- **Veli Ates** - Author and lead developer, developed as part of an M.Eng. thesis at FH Dortmund / DFKI (2025-2026).
- **Adrian Auer** - Thesis supervisor, DFKI Robotics Innovation Center.

This project was developed as part of the author's M.Eng. thesis in collaboration with the German Research Center for Artificial Intelligence (DFKI).

## Model Attribution & License

- DiversityLens source code is licensed under the MIT License. See `LICENSE` for details.
- FairFace pretrained model weights are from Kärkkäinen & Joo (WACV 2021, *FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age for Bias Measurement and Mitigation*) and are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
