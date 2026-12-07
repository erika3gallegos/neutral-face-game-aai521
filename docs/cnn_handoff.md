# CNN integration and verification

The repository contains the available CNN training and evaluation implementations in `src/models/train_improved.py` and `src/models/evaluate.py`. The notebook `notebooks/03_cnn_model_evaluation.ipynb` is a review notebook that preserves reported evaluation results and documents the available model artifacts and reproducibility limitations. The original `Ashley_Person2_Code.ipynb` file is not included in this repository. The trained GENKI-4K CNN and its configuration are included, while the original FER-2013 CNN weights and full per-image prediction results are unavailable. Consequently, the FER-2013 CNN results are preserved reported outputs rather than results from an independently reproduced evaluation.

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
