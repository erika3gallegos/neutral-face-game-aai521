"""Frozen CNN smile detector. Input frames are OpenCV BGR arrays."""
import time
from functools import lru_cache
from threading import Lock

from src.data.face import preprocess_face
from src.models.lite import load_frozen


_face_lock = Lock()

@lru_cache(maxsize=2)
def _load(task):
    return load_frozen(task)

def predict(frame, timestamp=None, *, include_expression=False):
    """Return the README contract. FER's optional binary score is separate from smile."""
    timestamp = time.time() if timestamp is None else float(timestamp)
    with _face_lock:
        face = preprocess_face(frame, single_face_only=True, max_detection_width=320)
    result = dict(timestamp=timestamp, face_usable=face.crop is not None, bbox=face.bbox,
                  is_neutral=False, scores={}, model="improved_genki_smile")
    if face.crop is None:
        return result
    crop = face.crop[None]
    model, config = _load("genki_smile")
    score = float(model.score(crop)[0])
    result.update(is_neutral=score < config["threshold"], scores={"neutral": 1-score, "smile": score})
    if include_expression:
        fer, fer_config = _load("fer_expression")
        expression = float(fer.score(crop)[0])
        result.update(expression_score=expression, expression_detected=expression >= fer_config["threshold"])
    return result

def predict_expression(frame_bgr, timestamp):
    """Return the dict consumed by the Streamlit scoring adapter."""
    out = predict(frame_bgr, timestamp)
    return dict(face_detected=out["face_usable"], smile_score=out["scores"].get("smile", 0.0),
                timestamp=out["timestamp"], bbox=out["bbox"])
