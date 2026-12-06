"""Smoke checks for the original GENKI-4K model and gameplay adapter."""
import hashlib
import json

import numpy as np
import pytest

from app.detectors import detector_spec, build_detector
from src import detector
from src.data import face
from src.data.config import MODELS, SPLITS


def test_original_genki_model_matches_metadata_and_split():
    config = json.loads((MODELS / "improved_genki_smile.json").read_text())
    model = (MODELS / "improved_genki_smile.tflite").read_bytes()
    assert model[4:8] == b"TFL3"
    assert hashlib.sha256(model).hexdigest() == config["model_sha256"]
    assert hashlib.md5((SPLITS / "genki4k.csv").read_bytes()).hexdigest()[:12] == config["split_file_md5"]
    spec = detector_spec("auto")
    assert spec.key == "cnn"
    assert spec.threshold == config["threshold"]


def test_missing_and_multiple_faces_never_score(monkeypatch):
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    for boxes in ([], [(2, 2, 30, 30), (50, 10, 30, 30)]):
        monkeypatch.setattr(face, "detect_faces", lambda *args, **kwargs: boxes)
        assert detector.predict_expression(frame, 12.25) == {
            "face_detected": False, "smile_score": 0., "timestamp": 12.25, "bbox": None}


def test_real_weights_with_controlled_face_crop(monkeypatch):
    pytest.importorskip("ai_edge_litert.interpreter")
    monkeypatch.setattr(face, "detect_faces", lambda *args, **kwargs: [(12, 10, 40, 40)])
    frame = np.random.default_rng(42).integers(0, 256, (80, 100, 3), dtype=np.uint8)
    pred = detector.predict(frame, 9.)
    item = build_detector(detector_spec("cnn")).predict(frame, 9.)
    assert pred["face_usable"] and item.face_detected
    assert item.timestamp == pred["timestamp"] == 9.
    assert item.bbox == pred["bbox"] == (8, 6, 48, 48)
    assert 0 <= item.smile_score == pred["scores"]["smile"] <= 1
    assert item.source == "cnn"
    assert np.isclose(sum(pred["scores"].values()), 1.)
    assert pred["is_neutral"] == (item.smile_score < detector_spec("cnn").threshold)
