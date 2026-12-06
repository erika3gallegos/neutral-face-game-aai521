# CNN integration and verification

The supplied `Ashley_Person2_Code.ipynb` contains the source of the CNN training, inference and evaluation modules. The original `improved_genki_smile.tflite` and `improved_genki_smile.json` are now included without alteration. The model SHA-256 and frozen GENKI manifest MD5 match the saved configuration. The validation-selected threshold is 0.42723551392555237. No model retraining is required for the game.

## Verify the CNN locally

Use the existing Python 3.12 virtual environment. The app uses LiteRT (`ai-edge-litert`) with one inference thread, not full TensorFlow. From the repository root:

```bash
source .venv/bin/activate
uv pip install -r requirements.txt
python -c 'import numpy as np; from app.detectors import detector_spec, build_detector; from src.models.lite import load_frozen; s = detector_spec(); assert s.key == "cnn"; build_detector(s); m, c = load_frozen("genki_smile"); score = float(m.score(np.zeros((1,64,64),dtype=np.uint8))[0]); assert 0 <= score <= 1; print(s.label, "threshold:", s.threshold, "smoke score:", score)'
NEUTRAL_FACE_MODEL=cnn python -m streamlit run app/streamlit_app.py
```

The smoke score is a synthetic-crop execution check, not an accuracy result. Test real webcam frames, one penalty per sustained smile, rearming, face loss pause and exported event data. The event log should record `model=cnn` at round start. The existing user interface is unchanged. The model is cached, and face detection uses a smaller search image while cropping from the original frame; frames with multiple detected faces are rejected, as in the supplied detector. The application does not need FER-2013 for smile inference.

## Research reproducibility

The extracted source modules preserve the supplied training and evaluation logic. The original FER CNN weights/configuration and original training histories/per-image predictions were not supplied; the existing review notebook preserves reported results for both tasks. Full paired re-evaluation requires the original FER model plus both frozen crop arrays. Do not overwrite the supplied GENKI weights when reproducing experiments; use a separate copy. The stored metrics are offline results, not live gameplay validation. The automated smoke checks and local webcam tests should pass before deployment; check cloud resource use independently.
