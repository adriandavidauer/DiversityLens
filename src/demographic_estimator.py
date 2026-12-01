"""
This module estimates age, gender, and race for detected faces in images and videos.

Face detection uses DeepFace's configurable detector backend (default: RetinaFace).
Demographic attribute estimation defaults to the FairFace ResNet-34 model executed
via ONNX Runtime (see ``src.fairface_estimator``), with DeepFace's legacy VGG-Face
attribute models still selectable via ``estimator="deepface"``.
"""

from pathlib import Path

import cv2
from deepface import DeepFace

from src.fairface_estimator import get_fairface_estimator
from src.logger import setup_logger

logger = setup_logger(__name__)

SUPPORTED_ESTIMATORS = ("fairface", "deepface")
FAIRFACE_EXPAND_PERCENTAGE = 25


def _validate_estimator(estimator: str) -> str:
    normalized = estimator.lower()
    if normalized not in SUPPORTED_ESTIMATORS:
        raise ValueError(
            f"Unsupported estimator '{estimator}'. Choose from: {', '.join(SUPPORTED_ESTIMATORS)}."
        )
    return normalized


def _passes_confidence(face, min_confidence):
    """Return True when the detected face confidence meets the threshold."""
    if min_confidence <= 0:
        return True
    confidence = face.get("face_confidence", face.get("confidence", 0))
    return confidence >= min_confidence


def _analyze_with_fairface(
    source,
    file_path: Path,
    detector_backend: str,
    min_confidence: float,
    fairface_model=None,
):
    """Detect and align faces via DeepFace, then run FairFace ONNX attribute inference."""
    # FairFace was trained on faces cropped with padding=0.25, so expanding the
    # detector box by 25% preserves head/hair context unless detection is skipped.
    is_skip = detector_backend == "skip"
    extracted = DeepFace.extract_faces(
        img_path=source,
        detector_backend=detector_backend,
        enforce_detection=False,
        align=not is_skip,
        expand_percentage=0 if is_skip else FAIRFACE_EXPAND_PERCENTAGE,
    )
    if not isinstance(extracted, list):
        extracted = [extracted]

    # Reuse a cached ONNX Runtime session so the model is loaded once per run.
    ff_estimator = get_fairface_estimator(model_path=fairface_model)
    processed_faces = []

    for face_obj in extracted:
        if not _passes_confidence(face_obj, min_confidence):
            continue
        face_rgb = face_obj.get("face")
        if face_rgb is None or getattr(face_rgb, "size", 0) == 0:
            continue

        pred = ff_estimator.predict(face_rgb)
        processed_faces.append(
            {
                "file": file_path.absolute(),
                "age": pred["age"],
                "age_bracket": pred["age_bracket"],
                "gender": pred["gender"],
                "race": pred["race"],
                "confidence": face_obj.get("confidence", 0),
            }
        )

    return processed_faces


def _analyze_with_deepface(
    source,
    file_path: Path,
    detector_backend: str,
    min_confidence: float,
):
    """Run legacy DeepFace VGG-Face age, gender, and race estimation."""
    results = DeepFace.analyze(
        img_path=source,
        actions=["age", "gender", "race"],
        detector_backend=detector_backend,
        enforce_detection=False,
        silent=True,
    )
    if not isinstance(results, list):
        results = [results]

    processed_faces = []
    for face in results:
        if "dominant_race" not in face:
            continue
        if not _passes_confidence(face, min_confidence):
            continue

        processed_faces.append(
            {
                "file": file_path.absolute(),
                "age": face["age"],
                "gender": face["dominant_gender"],
                "race": face["dominant_race"],
                "confidence": face.get("face_confidence", 0),
            }
        )

    return processed_faces


def analyze_image(
    image_path,
    detector_backend="retinaface",
    min_confidence=0.9,
    estimator="fairface",
    fairface_model=None,
):
    """
    Analyze a single image and return demographic estimates for every kept face.

    :param image_path: Path to the image file.
    :param detector_backend: DeepFace face detector backend (e.g. ``retinaface``, ``opencv``).
    :param min_confidence: Minimum detection confidence to retain a face (``0`` disables).
    :param estimator: Demographic attribute estimator (``fairface`` or ``deepface``).
    :param fairface_model: Optional local path to a FairFace ONNX model file.
    :return: List of dictionaries with demographic estimates for each face.
    """
    estimator_name = _validate_estimator(estimator)
    image_path = Path(image_path)
    img_str = str(image_path)

    if estimator_name == "fairface":
        return _analyze_with_fairface(
            img_str,
            image_path,
            detector_backend=detector_backend,
            min_confidence=min_confidence,
            fairface_model=fairface_model,
        )
    return _analyze_with_deepface(
        img_str,
        image_path,
        detector_backend=detector_backend,
        min_confidence=min_confidence,
    )


def analyze_video(
    video_path,
    skip_frames=1,
    detector_backend="retinaface",
    min_confidence=0.9,
    estimator="fairface",
    fairface_model=None,
):
    """
    Analyze video frames periodically and return demographic estimates for every kept face.

    :param video_path: Path to the video file (str or Path).
    :param skip_frames: Analyze every n-th frame. Use ``1`` to analyze all frames.
    :param detector_backend: DeepFace face detector backend.
    :param min_confidence: Minimum detection confidence to retain a face.
    :param estimator: Demographic attribute estimator (``fairface`` or ``deepface``).
    :param fairface_model: Optional local path to a FairFace ONNX model file.
    :return: List of dictionaries with demographic estimates for each face found.
    """
    estimator_name = _validate_estimator(estimator)
    video_path = Path(video_path)
    video_path_str = str(video_path)
    frame_step = max(1, int(skip_frames))

    cap = cv2.VideoCapture(video_path_str)
    if not cap.isOpened():
        logger.error("Could not open video: %s", video_path_str)
        return []

    results_data = []
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_step == 0:
                try:
                    # OpenCV returns frames in BGR order, and DeepFace's numpy
                    # entry points (analyze and extract_faces) expect BGR input.
                    # extract_faces converts cropped faces to RGB for FairFace.
                    if estimator_name == "fairface":
                        frame_results = _analyze_with_fairface(
                            frame,
                            video_path,
                            detector_backend=detector_backend,
                            min_confidence=min_confidence,
                            fairface_model=fairface_model,
                        )
                    else:
                        frame_results = _analyze_with_deepface(
                            frame,
                            video_path,
                            detector_backend=detector_backend,
                            min_confidence=min_confidence,
                        )
                    results_data.extend(frame_results)
                except Exception as exc:
                    logger.error("Frame %d failed for %s: %s", frame_count, video_path.name, exc)

            frame_count += 1
    finally:
        cap.release()

    return results_data
