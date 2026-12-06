# Neutral Face Game

**AAI-521 · Applied Computer Vision for AI · Team 7 · Fall 2026**

University of San Diego · Ashley Marx · Erika Gallegos · Hyunju Yu

A real-time webcam game that challenges players to keep a straight face while viewing funny images and GIFs. The system detects smiles, applies event-based scoring, and records round results. The research workflow compares a HOG + logistic regression baseline against an improved convolutional neural network (CNN) on the same frozen datasets and splits.

> **Integration status:** The original GENKI-4K CNN weights and configuration, together with the supplied CNN inference and training code, are included. The game selects this smile CNN by default. The HOG baseline remains available for comparison. The FER-2013 CNN weights and original per-image result files are not included; its saved notebook results are preserved. See [CNN verification](docs/cnn_handoff.md).

## Project workflow

| Stage | Notebook / entry point | Purpose |
|---|---|---|
| 1. Data preparation | [01 · Data Preparation and Exploration](notebooks/01_data_prep.ipynb) | Inspect, clean, crop, normalize and split both datasets. |
| 2. Baseline model | [02 · Baseline Model](notebooks/02_baseline.ipynb) | Train HOG + logistic regression, select thresholds and evaluate. |
| 3. Improved model | [03 · CNN Model and Evaluation](notebooks/03_cnn_model_evaluation.ipynb) | Review the reported CNN comparison and run GENKI inference; full paired evaluation requires both frozen CNNs and crop data. |
| 4. Game | [Streamlit application](app/streamlit_app.py) | Connect the team-trained smile detector to the webcam and scoring engine. |

The notebooks open in review mode using committed artifacts, without downloading or retraining on the raw datasets. Optional regeneration and reproducibility checks are clearly marked.

## Play the game

Each player starts with 100 points and selects a 20-, 30-, 45- or 60-second round. Funny images and GIFs rotate every six active seconds. A smile sustained for at least 0.35 seconds triggers a 10-point penalty; a continuous smile counts only once until a below-threshold signal has been sustained for at least 0.55 seconds. If the face is missing for 0.80 seconds, the countdown pauses until tracking resumes. The scoreboard and event log can be exported as CSV. The detector is a smile classifier, not a general emotion or mental-state detector.

### Run locally

Use Python 3.12 in a dedicated virtual environment (rather than installing into your system Python). The model was serialized with scikit-learn 1.9.1; the requirements file pins that version to avoid incompatible model loads. The CNN inference dependency follows the original notebook. Confirm wheel availability on your platform when installing.

```bash
# From the repository root
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Alternatively, if Python 3.12 is installed, use `python3.12 -m venv .venv` and `python -m pip install -r requirements.txt` instead of the uv commands. On Windows, activate with `.venv\Scripts\activate`.

Open http://localhost:8501, enable your camera, position your face in view and start a round. Stop Streamlit with Control+C.

The app selects the CNN automatically when its inference entry point, runtime adapter, and both GENKI model files are present. With none present, it uses the baseline. A partially merged handoff or failed model initialization raises an error, not a silent switch. To explicitly select the baseline or CNN for local testing:

```bash
NEUTRAL_FACE_MODEL=baseline python -m streamlit run app/streamlit_app.py
NEUTRAL_FACE_MODEL=cnn python -m streamlit run app/streamlit_app.py
```

The model-specific validation-selected threshold is the default game threshold. The sensitivity slider can adjust it before a round; adjustments are not part of the offline model evaluation. Round-start events record the active model and threshold. Browser webcam frames are sent to the app server for inference and are not deliberately recorded or saved by the application. Scores and event metadata are held in the current session, not a shared database.

### Streamlit Community Cloud

Deploy the existing repository with **`app/streamlit_app.py`** as the entry point and Python 3.12. The root `requirements.txt`, `packages.txt` and `.streamlit/config.toml` are the single sources of deployment configuration. TensorFlow training is not part of the app runtime. Test locally first, then deploy only after reviewing the changes. Browser camera permissions and the network's WebRTC/STUN/TURN behavior may affect connectivity.

## Datasets and preprocessing

| | GENKI-4K | FER-2013 |
|---|---|---|
| Dataset | [Kaggle GENKI-4K](https://www.kaggle.com/datasets/talhasar/genki4k) | [Kaggle FER-2013](https://www.kaggle.com/datasets/msambare/fer2013/data) |
| Task | Smile vs. non-smile | Other expression vs. neutral |
| Original size | 4,000 images | 35,887 images |
| Kept train / val / test | 2,787 / 599 / 600 | 26,906 / 3,507 / 3,557 |
| Split | Stratified 70/15/15, seed 42 | Official Training / PublicTest / PrivateTest |
| Cleaning | 14 near-duplicates removed | 1,903 near-duplicates (150 conflicting labels), 14 blank images removed |
| Face preprocessing | Largest Haar face, 10% margin; 118 center-crop fallbacks in the dataset | Already cropped |

Both pipelines produce 64 × 64 grayscale, histogram-equalized crops. The committed manifests record every image, its split, keep flag and drop reason. Live inference does not use center-crop fallback for a missing face. GENKI non-smile is not necessarily neutral, and the dataset lacks subject IDs, so subject-independent splits cannot be guaranteed. FER has class imbalance and label noise. The two models solve distinct binary tasks; only the GENKI smile score is intended for the game.

## Model comparison

The baseline tuning protocol selects hyperparameters on validation ROC-AUC and thresholds on validation balanced accuracy (Youden J), then freezes the model and threshold before testing. The following held-out numbers come from the saved CNN evaluation notebook; the CNN has not been rerun in this repository. See [reported notebook results](results/improved/reported_notebook/README.md) for provenance and [Notebook 03](notebooks/03_cnn_model_evaluation.ipynb) for the complete reported comparison.

| Task | Model | Accuracy | Balanced accuracy | Recall | False alarm rate | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| GENKI smile | Baseline | 87.33% | 87.41% | 86.42% | 11.59% | 0.9391 |
| GENKI smile | CNN | 89.00% | 88.69% | 92.59% | 15.22% | 0.9598 |
| FER expression | Baseline | 62.55% | 68.79% | 59.17% | 21.60% | 0.7569 |
| FER expression | CNN | 70.68% | 74.66% | 68.52% | 19.20% | 0.8204 |

The reported GENKI CNN detects more smiles but also produces more false alarms. Webcam performance and actual game penalties must be validated separately.

## System architecture

```mermaid
flowchart TD
    A[Browser webcam] --> B[Face detection and crop]
    B --> C[Shared preprocessing]
    C --> D[Team smile model]
    B -->|No face| E[Missing-face prediction]
    D --> F[Smile score and face status]
    E --> G[Game scoring and timer]
    F --> G
    G --> H[Scoreboard and event log]
```

The game's adapter (`app/detectors.py`) accepts the same inference contract from either team model. The frame is a BGR NumPy array, the timestamp comes from `time.monotonic()`, the score is in [0, 1], and the bounding box is in original-frame pixels. No webcam is opened by the model itself.

```python
# CNN inference interface
from src.detector import predict_expression
prediction = predict_expression(frame_bgr, timestamp=timestamp)
# {"face_detected": True, "smile_score": 0.87,
#  "timestamp": timestamp, "bbox": (x, y, width, height)}
```

The baseline implements the same interface at `src.models.baseline_detector.predict_expression`. The game applies its own threshold and temporal penalty logic; it does not treat the score as a calibrated emotional-state probability.

## Research setup and reproducibility

Install the research dependencies in the virtual environment:

```bash
uv pip install -r requirements-research.txt
python -m jupyter notebook
```

For Colab, clone the repository into the runtime (authenticate if the repository is private), then switch to the repository root and install `requirements-research.txt`. Open the numbered notebooks from the cloned project or run their cells from that working directory. Do not commit API tokens. To regenerate the data pipeline, download the Kaggle datasets using your local credentials:

```bash
kaggle datasets download -d talhasar/genki4k -p data/raw/genki4k --unzip
kaggle datasets download -d msambare/fer2013 -p data/raw/fer2013 --unzip
python -m src.data.check_raw
python -m src.data.prepare
python -m src.models.train --model baseline
```

Regeneration can overwrite frozen manifests, models and results. Preserve a copy and verify manifest hashes before comparing models. CNN training requires TensorFlow and frozen crops; full paired held-out evaluation additionally needs the original FER CNN files. See the verification guide. No raw datasets are included in the repository.

Run the automated tests:

```bash
python -m pytest tests -q
```

## Repository structure

```text
neutral-face-game-aai521/
├── README.md
├── requirements.txt              # lightweight app/inference dependencies
├── requirements-research.txt     # data, notebook and evaluation dependencies
├── packages.txt                  # Linux deployment libraries
├── .streamlit/config.toml        # app theme
├── app/
│   ├── streamlit_app.py          # user interface and webcam controls
│   ├── detectors.py              # model selection and prediction adapter
│   ├── webcam_bridge.py          # thread-safe frame processing
│   ├── scoring.py                # game rules and timers
│   ├── challenge_media.py        # image/GIF rotation
│   ├── report_tools.py           # scoreboard and CSV exports
│   └── assets/funny_images/      # challenge media
├── notebooks/                    # numbered research workflow
├── src/data/                     # shared data preparation and face preprocessing
├── src/models/                   # baseline, CNN inference and training code
├── data/splits/                  # frozen manifests; raw/processed ignored
├── models/                       # saved baseline and GENKI CNN weights/configurations
├── results/                      # data figures, baseline results, reported CNN results
├── tests/                        # data, model and app integration checks
└── docs/cnn_handoff.md           # CNN verification and reproducibility
```

## Team contributions

- **Hyunju Yu:** dataset exploration, preprocessing, frozen splits and baseline model.
- **Ashley Marx:** CNN modeling, model evaluation and baseline comparison.
- **Erika Gallegos:** Streamlit app, gameplay, scoring, deployment and system integration.

## References

- Whitehill, J., Littlewort, G., Fasel, I., Bartlett, M., & Movellan, J. (2009). Toward practical smile detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 31(11), 2106–2111. (GENKI-4K)
- Goodfellow, I. J., et al. (2013). Challenges in representation learning: A report on three machine learning contests. *ICONIP 2013*. (FER-2013)
