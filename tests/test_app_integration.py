"""Game integration checks independent of browser, camera, and CNN weights."""
import json
from pathlib import Path

import numpy as np
import pytest

from app.detectors import DetectorSpec, TeamDetector, detector_spec
from app.scoring import GameEngine, Prediction, SmileEventScorer
from app.webcam_bridge import LatestPrediction
from app.challenge_media import current_media


def test_baseline_uses_frozen_threshold():
    spec = detector_spec("baseline")
    assert spec.module == "src.models.baseline_detector"
    meta = json.loads((Path(__file__).resolve().parents[1] / "models/baseline_genki_smile.json").read_text())
    assert spec.threshold == meta["config"]["threshold"]


def test_auto_selects_cnn_only_when_entrypoint_and_config_present(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "src/models").mkdir()
    (tmp_path / "src/detector.py").write_text("# simulated handoff path")
    with pytest.raises(FileNotFoundError, match="Incomplete CNN handoff"):
        detector_spec("auto", tmp_path)
    (tmp_path / "models/improved_genki_smile.json").write_text(json.dumps({"threshold": 0.42723}))
    (tmp_path / "src/models/lite.py").write_text("# simulated runtime")
    (tmp_path / "models/improved_genki_smile.tflite").write_bytes(b"test double")
    spec = detector_spec("auto", tmp_path)
    assert spec.key == "cnn" and spec.module == "src.detector"
    assert spec.threshold == 0.42723


def test_cnn_explicit_mode_requires_handoff(tmp_path):
    with pytest.raises(FileNotFoundError, match="CNN handoff missing"):
        detector_spec("cnn", tmp_path)


def test_adapter_passes_frame_timestamp_and_score():
    spec = DetectorSpec("cnn", "test double", "src.detector", 0.4272)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    def predict_expression(frame_bgr, timestamp):
        assert frame_bgr is frame and timestamp == 12.5
        return {"face_detected": True, "smile_score": 0.83, "timestamp": timestamp,
                "bbox": (10, 20, 30, 40)}
    prediction = TeamDetector(spec, predict_expression).predict(frame, 12.5)
    assert prediction == Prediction(True, 0.83, 12.5, (10, 20, 30, 40), "cnn")


def test_missing_face_never_penalizes():
    spec = DetectorSpec("cnn", "test double", "src.detector", 0.4272)
    detector = TeamDetector(spec, lambda frame, timestamp: {"face_detected": False,
                            "smile_score": 0.9, "timestamp": timestamp, "bbox": None})
    p = detector.predict(np.zeros((2, 2, 3)), 1.0)
    assert not p.face_detected and p.smile_score == 0.0
    assert not SmileEventScorer().observe(p, 1.0)


def test_out_of_range_model_score_rejected():
    spec = DetectorSpec("cnn", "test double", "src.detector", 0.4272)
    detector = TeamDetector(spec, lambda frame, timestamp: {"face_detected": True, "smile_score": 1.2})
    with pytest.raises(ValueError):
        detector.predict(np.zeros((2, 2, 3)), 1.0)


def test_game_one_penalty_per_episode_and_rearm():
    game = GameEngine()
    game.scorer.threshold = 0.4272
    game.start("Test", 0.0, duration=20, model="cnn")
    for now in (0.1, 0.3, 0.5, 0.7):
        game.tick(Prediction(True, 0.8, now), now)
    assert game.points == 90 and game.penalties == 1
    for now in (0.9, 1.2, 1.5):
        game.tick(Prediction(True, 0.1, now), now)
    for now in (1.7, 1.9, 2.1, 2.3):
        game.tick(Prediction(True, 0.8, now), now)
    assert game.points == 80 and game.penalties == 2
    assert "model=cnn; threshold=0.42720000" in game.events[0].detail


def test_game_pauses_after_face_loss_and_resumes():
    game = GameEngine()
    game.start("Test", 0.0, duration=20)
    for now in (0.1, 0.4, 0.7, 1.0):
        game.tick(Prediction(False, 0.0, now), now)
    assert game.tracking_paused
    elapsed = game.active_elapsed
    game.tick(Prediction(False, 0.0, 1.3), 1.3)
    assert game.active_elapsed == elapsed
    game.tick(Prediction(True, 0.0, 1.5), 1.5)
    assert not game.tracking_paused and game.active_elapsed > elapsed


def test_stale_prediction_becomes_missing_face():
    latest = LatestPrediction()
    latest.publish(Prediction(True, 0.8, 1.0))
    assert latest.read(1.1)[0].face_detected
    assert not latest.read(2.1)[0].face_detected


def test_challenge_media_moved_correctly():
    n, path, total = current_media(0.0)
    assert n == 1 and path.is_file() and total == 8
    assert current_media(6.0)[0] == 2
