"""Small TensorFlow Lite runtime for float32 grayscale crops, shared by evaluation and game."""
import hashlib
import json
from threading import Lock

import numpy as np

from src.data.config import IMG_SIZE, MODELS


class LiteCNN:
    def __init__(self, binary):
        from ai_edge_litert.interpreter import Interpreter

        self.interpreter = Interpreter(model_content=binary, num_threads=1)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]["index"]
        self.output = self.interpreter.get_output_details()[0]["index"]
        self.lock = Lock()

    def score(self, crops):
        values = np.asarray(crops)
        if values.ndim != 3 or values.shape[1:] != (IMG_SIZE, IMG_SIZE):
            raise ValueError(f"Expected N by {IMG_SIZE} by {IMG_SIZE} grayscale crops")
        scores = np.empty(len(values), dtype=np.float32)
        with self.lock:
            for i, crop in enumerate(values):
                self.interpreter.set_tensor(self.input, crop[None, ..., None].astype(np.float32))
                self.interpreter.invoke()
                scores[i] = self.interpreter.get_tensor(self.output).item()
        return scores

def load_frozen(task):
    stem = MODELS / f"improved_{task}"
    config = json.loads(stem.with_suffix(".json").read_text())
    binary = stem.with_suffix(".tflite").read_bytes()
    if hashlib.sha256(binary).hexdigest() != config["model_sha256"]:
        raise ValueError(f"Model and threshold files do not match for {task}")
    return LiteCNN(binary), config
