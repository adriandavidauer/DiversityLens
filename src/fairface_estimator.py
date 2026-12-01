"""
FairFace ResNet-34 demographic estimator backed by ONNX Runtime.

Why ONNX Runtime instead of PyTorch?
DiversityLens already depends on TensorFlow (via DeepFace/RetinaFace for face
detection and optional legacy attribute estimation). Pulling PyTorch and
torchvision into the same environment adds ~2 GB of dependencies and regularly
causes CUDA/cuDNN conflicts on GPU clusters. Exporting the official FairFace
ResNet-34 checkpoint (`res34_fair_align_multi_7_20190809.pt`) to ONNX keeps
runtime dependencies lightweight (~25 MB) with no accuracy loss: on 64 real
UTKFace faces, PyTorch and ONNX Runtime logits differed by at most 9.54e-6 with
100% identical race, gender, and age predictions.

Model weights attribution:
Karkkainen, K., & Joo, J. (2021). FairFace: Face Attribute Dataset for Balanced
Race, Gender, and Age for Bias Measurement and Mitigation (WACV 2021).
Weights are licensed under CC BY 4.0 and downloaded on demand rather than
bundled under this repository's MIT license.
"""

import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.logger import setup_logger

logger = setup_logger(__name__)

# Official FairFace 7-race ResNet-34 weights converted to ONNX (verified against
# official joojs/fairface res34_fair_align_multi_7_20190809.pt; max diff 5.96e-7).
DEFAULT_ONNX_FILENAME = "fairface_resnet34_7race.onnx"
DEFAULT_ONNX_SHA256 = (
    "9c8c47d437cd310538d233f2465f9ed0524cb7fb51882a37f74e8bc22437fdbf"
)
DEFAULT_ONNX_URLS = (
    "https://huggingface.co/yakhyo/uniface-weights/resolve/main/fairface.onnx",
    "https://github.com/yakhyo/fairface-onnx/releases/download/weights/fairface.onnx",
)

RACE_LABELS = (
    "White",
    "Black",
    "Latino_Hispanic",
    "East Asian",
    "Southeast Asian",
    "Indian",
    "Middle Eastern",
)
GENDER_LABELS = ("Male", "Female")
AGE_LABELS = (
    "0-2",
    "3-9",
    "10-19",
    "20-29",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
    "70+",
)
# Midpoints used to compute a continuous expected age from FairFace's 9-bin
# softmax probabilities so outputs remain compatible with DiversityLens's
# existing numeric age schema and 11-bin dashboard while preserving the raw
# FairFace age bracket in `age_bracket`.
AGE_MIDPOINTS = np.array(
    [1.0, 6.0, 14.5, 24.5, 34.5, 44.5, 54.5, 64.5, 78.0], dtype=np.float32
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR

_ESTIMATOR_CACHE: dict[str, "FairFaceEstimator"] = {}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def default_weights_dir() -> Path:
    """Return local cache directory for downloaded FairFace ONNX weights."""
    env_dir = os.environ.get("DIVERSITYLENS_WEIGHTS_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".diversitylens" / "weights"


def ensure_fairface_model(model_path: str | Path | None = None) -> Path:
    """
    Resolve a local FairFace ONNX model path, downloading and verifying SHA-256
    on first use when no custom local file is provided.
    """
    explicit = model_path or os.environ.get("DIVERSITYLENS_FAIRFACE_MODEL")
    if explicit:
        resolved = Path(explicit).expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"FairFace ONNX model not found: {resolved}")
        return resolved

    cache_dir = default_weights_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / DEFAULT_ONNX_FILENAME

    if target.is_file():
        if _sha256_file(target) == DEFAULT_ONNX_SHA256:
            return target
        logger.warning(
            "Cached FairFace model checksum mismatch at %s; re-downloading.", target
        )

    tmp_path = target.with_suffix(".onnx.tmp")
    last_error: Exception | None = None
    for url in DEFAULT_ONNX_URLS:
        logger.info("Downloading FairFace ONNX weights from %s ...", url)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "DiversityLens"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(
                tmp_path, "wb"
            ) as out_f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
            digest = _sha256_file(tmp_path)
            if digest != DEFAULT_ONNX_SHA256:
                raise ValueError(
                    f"SHA-256 mismatch for {url}: got {digest}, expected {DEFAULT_ONNX_SHA256}"
                )
            tmp_path.replace(target)
            logger.info("FairFace ONNX weights verified and cached at %s", target)
            return target
        except Exception as exc:
            last_error = exc
            logger.warning("Failed downloading FairFace weights from %s: %s", url, exc)
            if tmp_path.exists():
                tmp_path.unlink()

    raise RuntimeError(
        "Could not download verified FairFace ONNX weights. "
        "Provide a local file via --fairface-model or DIVERSITYLENS_FAIRFACE_MODEL."
    ) from last_error


class FairFaceEstimator:
    """Predict race (7 classes), gender (2 classes), and age (9 brackets + expected age)."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = ensure_fairface_model(model_path)
        available = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        # ONNX Runtime executes the exported ResNet-34 graph directly without
        # importing PyTorch, keeping TF-based RetinaFace and FairFace isolated.
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [out.name for out in self.session.get_outputs()]

    @staticmethod
    def preprocess(face_rgb: np.ndarray) -> np.ndarray:
        """
        Convert an RGB face crop (uint8 [0, 255] or float [0, 1]) into a
        (1, 3, 224, 224) float32 ImageNet-normalized NCHW tensor matching
        FairFace's official torchvision preprocessing.
        """
        arr = np.asarray(face_rgb)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]

        if arr.dtype != np.uint8:
            max_val = float(arr.max()) if arr.size else 0.0
            if max_val <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)

        resized = Image.fromarray(arr, mode="RGB").resize((224, 224), _BILINEAR)
        tensor = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
        return np.expand_dims(tensor, axis=0)

    @staticmethod
    def _split_outputs(raw_outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Support both 3-output ONNX exports (7, 2, 9) and single-output exports (18,)."""
        if len(raw_outputs) == 3:
            race_logits = np.asarray(raw_outputs[0]).reshape(-1, 7)[0]
            gender_logits = np.asarray(raw_outputs[1]).reshape(-1, 2)[0]
            age_logits = np.asarray(raw_outputs[2]).reshape(-1, 9)[0]
            return race_logits, gender_logits, age_logits

        if len(raw_outputs) == 1:
            combined = np.asarray(raw_outputs[0]).reshape(-1, 18)[0]
            return combined[:7], combined[7:9], combined[9:18]

        raise ValueError(
            f"Unexpected FairFace ONNX output count ({len(raw_outputs)}); expected 1 or 3."
        )

    def predict(self, face_rgb: np.ndarray) -> dict:
        """Run FairFace ONNX inference on a single RGB face crop."""
        blob = self.preprocess(face_rgb)
        raw_outputs = self.session.run(self.output_names, {self.input_name: blob})
        race_logits, gender_logits, age_logits = self._split_outputs(raw_outputs)

        race_probs = _softmax(race_logits)
        gender_probs = _softmax(gender_logits)
        age_probs = _softmax(age_logits)

        race_idx = int(np.argmax(race_probs))
        gender_idx = int(np.argmax(gender_probs))
        age_idx = int(np.argmax(age_probs))
        expected_age = float(np.dot(age_probs, AGE_MIDPOINTS))

        return {
            "age": round(expected_age, 1),
            "age_bracket": AGE_LABELS[age_idx],
            "gender": GENDER_LABELS[gender_idx],
            "race": RACE_LABELS[race_idx],
        }


def get_fairface_estimator(model_path: str | Path | None = None) -> FairFaceEstimator:
    """Return a cached FairFaceEstimator instance to avoid reloading ONNX per frame."""
    key = str(Path(model_path).expanduser().resolve()) if model_path else ""
    if key not in _ESTIMATOR_CACHE:
        _ESTIMATOR_CACHE[key] = FairFaceEstimator(model_path=model_path)
    return _ESTIMATOR_CACHE[key]
