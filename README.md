# Neutral Face Game

**AAI-521 · Applied Computer Vision for AI · Team 7 · Fall 2026**  
University of San Diego  
Ashley Marx · Erika Gallegos · Hyunju Yu

A real-time computer vision game that challenges players to keep a straight face while viewing humorous images and GIFs. The application uses a live webcam feed and a trained convolutional neural network (CNN) to detect smiles and update the player's score.

**[Play the Neutral Face Game on Streamlit](https://usd-neutral-face-game-team7.streamlit.app/)**

## How to Play

1. Enter your name, select a round duration, and activate your webcam.
2. Start the round with 100 points.
3. Try not to laugh as images and GIFs change every six seconds of active play.
4. Lose 10 points for each confirmed smile event. A sustained smile counts only once.
5. Finish the round and compare scores using the scoreboard.

The default smile sensitivity threshold is 0.43. A lower threshold makes smile detection more sensitive. If your face is not detected, the timer automatically pauses after 0.80 seconds.

## Run the App Locally

Install [Python 3.12](https://www.python.org/downloads/) and clone this repository or download it as a ZIP from GitHub (**Code → Download ZIP**). Extract the ZIP and open a terminal in the extracted project folder.

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser and allow camera access. Press **Ctrl+C** in the terminal to stop the app.

The trained smile CNN is included and selected automatically. No dataset download or model retraining is required. Installation requires compatible dependency wheels for your platform.

## Project Workflow

The project compares a HOG + logistic regression baseline with a CNN using two datasets:

- [GENKI-4K](https://www.kaggle.com/datasets/talhasar/genki4k): smile vs. non-smile classification.
- [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013/data): neutral vs. other facial expressions.

| Notebook | Description |
|---|---|
| [01 — Data Preparation](notebooks/01_data_prep.ipynb) | Data exploration, preprocessing, and frozen splits |
| [02 — Baseline Model](notebooks/02_baseline.ipynb) | HOG + logistic regression training and evaluation |
| [03 — CNN Model and Evaluation](notebooks/03_cnn_model_evaluation.ipynb) | CNN evaluation, model comparison, and GENKI inference |

The notebooks include saved results and support review without downloading the raw datasets. To run them locally, install the research dependencies in the same virtual environment:

```bash
python -m pip install -r requirements-research.txt
python -m jupyter notebook
```

For Google Colab, clone or upload the repository and install `requirements-research.txt` from the project root. See the notebooks for optional data preparation and training instructions.

## Model Performance

Reported held-out test results:

| Dataset | HOG + logistic regression | CNN |
|---|---:|---:|
| GENKI-4K accuracy | 87.33% | 89.00% |
| FER-2013 accuracy | 62.55% | 70.68% |

See [full model comparison](results/improved/reported_notebook/model_comparison.csv) and [CNN verification and reproducibility](docs/cnn_handoff.md). The original GENKI CNN is included; the original FER CNN weights and per-image results are not included. These are offline classification results, not live gameplay performance.

## Repository Structure

```text
app/          Streamlit game, webcam processing, scoring, and media
notebooks/    Data preparation, baseline, and CNN evaluation
src/          Data processing, training, and inference code
data/splits/  Frozen dataset split manifests
models/       Saved models and configuration files
results/      Evaluation results and figures
tests/        Automated tests
docs/         Model integration and reproducibility details
```

## Team Contributions

- **Hyunju Yu:** Data preparation and baseline model.
- **Ashley Marx:** CNN development and model evaluation.
- **Erika Gallegos:** Game application, scoring, testing, and system integration.

## Privacy

Webcam frames are transmitted to the app server for inference but are not intentionally recorded or stored. Players can export scores and gameplay event logs as CSV files.
