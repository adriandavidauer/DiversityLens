import hashlib

import numpy as np
import pytest

from src import fairface_estimator as ff


def test_preprocess_handles_uint8_and_float_rgb():
    uint8_face = np.full((80, 60, 3), 128, dtype=np.uint8)
    float_face = uint8_face.astype(np.float32) / 255.0

    blob_u8 = ff.FairFaceEstimator.preprocess(uint8_face)
    blob_f = ff.FairFaceEstimator.preprocess(float_face)

    assert blob_u8.shape == (1, 3, 224, 224)
    assert blob_u8.dtype == np.float32
    assert np.allclose(blob_u8, blob_f, atol=1e-5)


def test_split_outputs_supports_three_tensors_and_single_tensor():
    race = np.arange(7, dtype=np.float32).reshape(1, 7)
    gender = np.array([[0.2, 1.5]], dtype=np.float32)
    age = np.arange(9, dtype=np.float32).reshape(1, 9)

    r3, g3, a3 = ff.FairFaceEstimator._split_outputs([race, gender, age])
    combined = np.concatenate([race, gender, age], axis=1)
    r1, g1, a1 = ff.FairFaceEstimator._split_outputs([combined])

    assert np.array_equal(r3, r1)
    assert np.array_equal(g3, g1)
    assert np.array_equal(a3, a1)


def test_predict_returns_expected_age_and_argmax_labels(monkeypatch, tmp_path):
    dummy_model = tmp_path / "dummy.onnx"
    dummy_model.write_bytes(b"onnx")

    class FakeMeta:
        def __init__(self, name):
            self.name = name

    class FakeSession:
        def __init__(self, *_args, **_kwargs):
            pass

        def get_inputs(self):
            return [FakeMeta("input")]

        def get_outputs(self):
            return [FakeMeta("race"), FakeMeta("gender"), FakeMeta("age")]

        def run(self, _output_names, feed):
            assert feed["input"].shape == (1, 3, 224, 224)
            race_logits = np.array([[-5, 10, -5, -5, -5, -5, -5]], dtype=np.float32)
            gender_logits = np.array([[-5, 10]], dtype=np.float32)
            age_logits = np.array(
                [[-5, -5, -5, 10, -5, -5, -5, -5, -5]], dtype=np.float32
            )
            return [race_logits, gender_logits, age_logits]

    monkeypatch.setattr(ff.ort, "InferenceSession", FakeSession)
    estimator = ff.FairFaceEstimator(model_path=dummy_model)
    pred = estimator.predict(np.zeros((100, 100, 3), dtype=np.uint8))

    assert pred["race"] == "Black"
    assert pred["gender"] == "Female"
    assert pred["age_bracket"] == "20-29"
    assert abs(pred["age"] - 24.5) < 0.2


def test_ensure_fairface_model_missing_custom_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ff.ensure_fairface_model(tmp_path / "missing.onnx")


def test_ensure_fairface_model_uses_verified_cache(monkeypatch, tmp_path):
    cached = tmp_path / ff.DEFAULT_ONNX_FILENAME
    payload = b"verified-fairface-onnx"
    cached.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    monkeypatch.setenv("DIVERSITYLENS_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.delenv("DIVERSITYLENS_FAIRFACE_MODEL", raising=False)
    monkeypatch.setattr(ff, "DEFAULT_ONNX_SHA256", digest)

    assert ff.ensure_fairface_model() == cached
