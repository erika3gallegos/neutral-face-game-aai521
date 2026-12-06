"""Connect the team's saved models to the game without changing scoring rules.

The CNN handoff exposes src.detector.predict_expression(frame_bgr, timestamp).
Use the frozen GENKI smile threshold from that model's metadata. The HOG
baseline is an explicitly labeled interim option, not a substitute CNN.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import threading

from app.scoring import Prediction

ROOT = Path(__file__).resolve().parents[1]
_INFERENCE_LOCK = threading.Lock()  # Protect cached/shared model interpreters.


@dataclass(frozen=True)
class DetectorSpec:
    key: str
    label: str
    module: str
    threshold: float


def detector_spec(mode: str | None = None, root: Path = ROOT) -> DetectorSpec:
    """Select a model and its own frozen threshold, never a silent fallback.

    auto: choose CNN when its entry point, adapter, and both model files are present;
    otherwise use the baseline when none is present. A partial CNN handoff is an error.
    Set NEUTRAL_FACE_MODEL=cnn or baseline to request one explicitly.
    """
    mode = (mode or os.getenv("NEUTRAL_FACE_MODEL", "auto")).strip().lower()
    cnn_entry = root / "src/detector.py"
    cnn_meta = root / "models/improved_genki_smile.json"
    cnn_assets = (cnn_entry, cnn_meta, root / "models/improved_genki_smile.tflite",
                  root / "src/models/lite.py")
    present = [p.is_file() for p in cnn_assets]
    if mode == "auto":
        if any(present) and not all(present):
            raise FileNotFoundError("Incomplete CNN handoff: need detector, LiteRT adapter, and both GENKI model files. See docs/cnn_handoff.md.")
        mode = "cnn" if all(present) else "baseline"
    if mode == "cnn":
        if not all(present):
            raise FileNotFoundError("CNN handoff missing. See docs/cnn_handoff.md.")
        meta = json.loads(cnn_meta.read_text())
        threshold = float(meta["threshold"])
        spec = DetectorSpec("cnn", "Team CNN · GENKI-4K smile detector", "src.detector", threshold)
    elif mode == "baseline":
        meta_path = root / "models/baseline_genki_smile.json"
        if not (root / "models/baseline_genki_smile.joblib").is_file():
            raise FileNotFoundError("Frozen GENKI baseline weights are missing.")
        threshold = float(json.loads(meta_path.read_text())["config"]["threshold"])
        spec = DetectorSpec("baseline", "Team HOG + logistic regression baseline", "src.models.baseline_detector", threshold)
    else:
        raise ValueError("NEUTRAL_FACE_MODEL must be auto, cnn, or baseline.")
    if not 0 < spec.threshold < 1:
        raise ValueError("Frozen model threshold must be between 0 and 1.")
    return spec


class TeamDetector:
    """Translate a team inference function into the game's Prediction type."""

    def __init__(self, spec: DetectorSpec, predict_expression):
        self.spec = spec
        self.predict_expression = predict_expression

    def predict(self, frame_bgr, timestamp: float) -> Prediction:
        # Shared TensorFlow Lite / LiteRT interpreters may not be thread-safe.
        with _INFERENCE_LOCK:
            raw = self.predict_expression(frame_bgr, timestamp=timestamp)
        if not isinstance(raw, dict):
            raise TypeError("Expected a prediction dictionary from the team model.")
        face = bool(raw["face_detected"])
        score = float(raw["smile_score"])
        if not 0.0 <= score <= 1.0:
            raise ValueError("Model smile_score must be in [0, 1].")
        bbox = raw.get("bbox")
        return Prediction(face_detected=face,
                          smile_score=score if face else 0.0,
                          timestamp=timestamp,
                          bbox=tuple(map(int, bbox)) if face and bbox is not None else None,
                          source=self.spec.key)


def build_detector(spec: DetectorSpec | None = None) -> TeamDetector:
    spec = spec or detector_spec()
    module = importlib.import_module(spec.module)
    predict_expression = getattr(module, "predict_expression")
    if not callable(predict_expression):
        raise TypeError(f"{spec.module}.predict_expression must be callable.")
    # Load the selected model up front so incompatible weights or dependencies
    # fail before the camera starts. Both model loaders cache their results.
    if spec.key == "baseline":
        module._model()
    else:
        module._load("genki_smile")
    return TeamDetector(spec, predict_expression)
