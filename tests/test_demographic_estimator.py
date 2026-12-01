import sys
import types

import numpy as np
import pytest


def _import_estimator_module():
    deepface_stub = types.ModuleType("deepface")
    deepface_stub.DeepFace = type(
        "DeepFace",
        (),
        {
            "analyze": staticmethod(lambda **_: []),
            "extract_faces": staticmethod(lambda **_: []),
        },
    )
    sys.modules.setdefault("deepface", deepface_stub)

    from src import demographic_estimator

    return demographic_estimator


def test_passes_confidence_helper():
    estimator = _import_estimator_module()
    assert estimator._passes_confidence({"face_confidence": 0.95}, 0.9)
    assert estimator._passes_confidence({"confidence": 0.95}, 0.9)
    assert not estimator._passes_confidence({"face_confidence": 0.2}, 0.9)
    assert not estimator._passes_confidence({"confidence": 0.2}, 0.9)
    assert estimator._passes_confidence({"face_confidence": 0.2}, 0.0)


def test_invalid_estimator_raises_value_error(tmp_path):
    estimator = _import_estimator_module()
    image_path = tmp_path / "sample.jpg"
    image_path.write_bytes(b"jpg")

    with pytest.raises(ValueError, match="Unsupported estimator"):
        estimator.analyze_image(image_path, estimator="unknown")


def test_analyze_image_fairface_default_applies_confidence_and_padding(
    monkeypatch, tmp_path
):
    estimator = _import_estimator_module()
    image_path = tmp_path / "sample.jpg"
    image_path.write_bytes(b"jpg")

    captured_kwargs = {}

    def fake_extract_faces(**kwargs):
        captured_kwargs.update(kwargs)
        return [
            {
                "face": np.full((64, 64, 3), 0.5, dtype=np.float32),
                "confidence": 0.96,
            },
            {
                "face": np.full((64, 64, 3), 0.5, dtype=np.float32),
                "confidence": 0.35,
            },
        ]

    class FakeFairFace:
        def predict(self, face_rgb):
            assert face_rgb.shape == (64, 64, 3)
            return {
                "age": 26.4,
                "age_bracket": "20-29",
                "gender": "Female",
                "race": "White",
            }

    monkeypatch.setattr(estimator.DeepFace, "extract_faces", fake_extract_faces)
    monkeypatch.setattr(
        estimator, "get_fairface_estimator", lambda model_path=None: FakeFairFace()
    )

    filtered = estimator.analyze_image(
        image_path, detector_backend="retinaface", min_confidence=0.9
    )
    unfiltered = estimator.analyze_image(
        image_path, detector_backend="retinaface", min_confidence=0.0
    )

    assert captured_kwargs["expand_percentage"] == 25
    assert captured_kwargs["align"] is True
    assert len(filtered) == 1
    assert filtered[0]["age"] == 26.4
    assert filtered[0]["age_bracket"] == "20-29"
    assert filtered[0]["gender"] == "Female"
    assert filtered[0]["race"] == "White"
    assert filtered[0]["confidence"] == 0.96
    assert len(unfiltered) == 2


def test_analyze_image_deepface_applies_confidence_filter(monkeypatch, tmp_path):
    estimator = _import_estimator_module()
    image_path = tmp_path / "sample.jpg"
    image_path.write_bytes(b"jpg")

    def fake_analyze(**kwargs):
        return [
            {
                "age": 30,
                "dominant_gender": "Man",
                "dominant_race": "white",
                "face_confidence": 0.95,
            },
            {
                "age": 20,
                "dominant_gender": "Woman",
                "dominant_race": "asian",
                "face_confidence": 0.3,
            },
        ]

    monkeypatch.setattr(estimator.DeepFace, "analyze", fake_analyze)

    filtered = estimator.analyze_image(
        image_path,
        detector_backend="retinaface",
        min_confidence=0.9,
        estimator="deepface",
    )
    unfiltered = estimator.analyze_image(
        image_path,
        detector_backend="retinaface",
        min_confidence=0.0,
        estimator="deepface",
    )

    assert len(filtered) == 1
    assert filtered[0]["confidence"] == 0.95
    assert len(unfiltered) == 2


def test_analyze_video_respects_frame_step_and_confidence_deepface(
    monkeypatch, tmp_path
):
    estimator = _import_estimator_module()
    video_path = tmp_path / "sample.mp4"
    video_path.write_bytes(b"mp4")

    frames = ["frame0", "frame1", "frame2"]

    class FakeCapture:
        def __init__(self, video_path_str):
            self.video_path_str = video_path_str
            self.index = 0

        def isOpened(self):
            return True

        def read(self):
            if self.index >= len(frames):
                return False, None
            frame = frames[self.index]
            self.index += 1
            return True, frame

        def release(self):
            return None

    analyzed_frames = []

    def fake_analyze(**kwargs):
        analyzed_frames.append(kwargs["img_path"])
        return {
            "age": 30,
            "dominant_gender": "Man",
            "dominant_race": "white",
            "face_confidence": 0.95,
        }

    monkeypatch.setattr(estimator.cv2, "VideoCapture", FakeCapture)

    def fail_if_converted(*_args, **_kwargs):
        raise AssertionError("video frames must reach DeepFace unconverted (BGR)")

    monkeypatch.setattr(estimator.cv2, "cvtColor", fail_if_converted)
    monkeypatch.setattr(estimator.DeepFace, "analyze", fake_analyze)

    results = estimator.analyze_video(
        str(video_path),
        skip_frames=2,
        detector_backend="retinaface",
        min_confidence=0.9,
        estimator="deepface",
    )

    assert analyzed_frames == ["frame0", "frame2"]
    assert len(results) == 2
    assert results[0]["file"] == video_path.absolute()


def test_analyze_video_accepts_string_path_with_fairface(monkeypatch, tmp_path):
    estimator = _import_estimator_module()
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"mp4")

    frames = ["f0", "f1", "f2"]

    class FakeCapture:
        def __init__(self, _video_path_str):
            self.index = 0

        def isOpened(self):
            return True

        def read(self):
            if self.index >= len(frames):
                return False, None
            frame = frames[self.index]
            self.index += 1
            return True, frame

        def release(self):
            return None

    seen_frames = []

    def fake_extract_faces(**kwargs):
        seen_frames.append(kwargs["img_path"])
        return [
            {
                "face": np.zeros((32, 32, 3), dtype=np.uint8),
                "confidence": 0.98,
            }
        ]

    class FakeFairFace:
        def predict(self, _face_rgb):
            return {
                "age": 34.5,
                "age_bracket": "30-39",
                "gender": "Male",
                "race": "Black",
            }

    monkeypatch.setattr(estimator.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(estimator.DeepFace, "extract_faces", fake_extract_faces)
    monkeypatch.setattr(
        estimator, "get_fairface_estimator", lambda model_path=None: FakeFairFace()
    )

    results = estimator.analyze_video(
        str(video_path),
        skip_frames=2,
        detector_backend="retinaface",
        min_confidence=0.9,
    )

    assert seen_frames == ["f0", "f2"]
    assert len(results) == 2
    assert results[0]["file"] == video_path.absolute()
    assert results[0]["gender"] == "Male"
    assert results[0]["age_bracket"] == "30-39"
