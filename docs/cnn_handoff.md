# Complete the CNN handoff

The uploaded repository contained `notebooks/Ashley_Marx_Person_2.ipynb`, which loaded a separate `Ashley_Person2_Code.zip` archive (the saved Colab output showed `Ashley_Person2_Code .zip`). Neither the archive nor the CNN source/weights was present in the exported tree or included Git history. Do not retrain a replacement model or infer the network architecture from reported metrics.

## 1. Obtain the original artifacts

Ask for the original ZIP from Ashley. Based on the notebook, it must include at least the following files (the exact CNN weight filenames and any additional helper modules must be checked against the handoff itself):

- `src/detector.py` — exposes `predict_expression(frame_bgr, timestamp)`.
- `src/models/train_improved.py` and `src/models/frozen_crops.py`.
- `src/models/evaluate.py` and any model/inference helper modules.
- `models/improved_genki_smile.json`, `models/improved_fer_expression.json` and the actual trained model files referenced by the code/configurations (the notebook installs LiteRT).
- `results/improved/` — original training curves/CSVs, test predictions, evaluation tables and figures.

The notebook reports a GENKI validation-selected threshold of **0.4272** (rounded) and a FER threshold of **0.5266**. The app reads the exact GENKI value from the model JSON rather than hard-coding the rounded value. Confirm `src/detector.py` actually uses the GENKI smile score, not a FER non-neutral score or a thresholded class label.

## 2. Merge on an integration branch

Extract the ZIP into a separate temporary directory first and review its layout and code. Copy new CNN source files, trained model artifacts and original results into the corresponding `src/`, `models/` and `results/improved/` paths. Do **not** overwrite the frozen `data/splits/` manifests, existing baseline weights, shared preprocessing or app. Compare any overlapping files (especially `src/models/train.py`, `src/data/`, and the requirements) before merging. The snapshot in `results/improved/reported_notebook/` is only provenance, not a substitute for the original result files. Use Git LFS or a documented reproducible download if any model file exceeds GitHub limits.

The cleaned app expects the existing `src.detector.predict_expression` interface demonstrated in the original notebook. Once both that entry point and the GENKI model JSON exist, `auto` selects the CNN. Missing imports/weights or inference errors are surfaced in the app; they do not cause silent fallback. The exact weight loading, preprocessing, input shape, score orientation, and any combined-model behavior still need to be reviewed against the actual source. The shared adapter serializes model calls for thread safety.

## 3. Verify the actual CNN before deployment

Install dependencies with Python 3.12 from the repository root. Verify all CNN files and import the detector, then test a blank frame and a real, permitted face image (smile and non-smile), checking the bounding box and score against the CNN's original predictions. A blank frame alone does not prove the weights work.

```bash
python -m pytest tests -q
NEUTRAL_FACE_MODEL=cnn python -m streamlit run app/streamlit_app.py
```

Confirm the app displays **Team CNN · GENKI-4K smile detector**, not the baseline. It must initialize and produce valid predictions on live frames. Check the default sensitivity matches the GENKI model configuration. Run a 20-second round and verify sustained smiles, one penalty per continuous episode, rearming, missing-face pause, and CSV metadata. Compare webcam inference performance and false alarms under different lighting and pose. If inference is slow, profile first; do not change input normalization or weights merely to reduce latency. Review the original notebook and rerun the optional reproducibility/evaluation checks only with the exact frozen crops and manifests.

## 4. Publish

Review the diff, commit the handoff and tests to the integration branch, and merge via a pull request. Keep the Streamlit entry point `app/streamlit_app.py`. The CNN app is not considered verified until the tests above pass with the original weights and a real webcam.
