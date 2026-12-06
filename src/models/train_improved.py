"""Train binary CNNs on frozen training rows and select checkpoints and thresholds on validation."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score

from src.data.config import IMG_SIZE, MODELS, RESULTS, SEED
from src.models.frozen_crops import check_manifest
from src.models.train_baseline import TASKS, load, metrics, split_hash, youden_threshold

BATCH_SIZE = 128
EPOCHS = {"genki_smile": 18, "fer_expression": 14}
PATIENCE = 4

def make_cnn():
    layer = tf.keras.layers
    image = tf.keras.Input((IMG_SIZE, IMG_SIZE, 1), dtype="float32")
    x = layer.Rescaling(1 / 255.0)(image)
    x = layer.AveragePooling2D(2)(x)
    for filters in (16, 32, 48):
        x = layer.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layer.MaxPooling2D(2)(x)
    x = layer.Flatten()(x)
    x = layer.Dense(64, activation="relu")(x)
    x = layer.Dropout(0.3)(x)
    model = tf.keras.Model(image, layer.Dense(1, activation="sigmoid")(x))
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="binary_crossentropy")
    return model

def scores(model, X):
    return np.concatenate([model(X[i:i+BATCH_SIZE, ..., None], training=False).numpy().ravel()
                           for i in range(0, len(X), BATCH_SIZE)])

def train(task, epochs):
    check_manifest(task)
    tag = TASKS[task]["tag"]
    df, X = load(tag)
    tr, va = (df.split == "train").values, (df.split == "val").values
    Xtr, ytr = X[tr], df.loc[tr, "game_label"].to_numpy()
    Xva, yva = X[va], df.loc[va, "game_label"].to_numpy()
    del X
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(SEED)
    model = make_cnn()
    class_weights = len(ytr) / (2 * np.bincount(ytr))
    best_auc, best_epoch, history = -1., 0, []
    for epoch in range(1, epochs + 1):
        model.reset_metrics()
        order = rng.permutation(len(Xtr))
        for start in range(0, len(order), BATCH_SIZE):
            ix = order[start:start+BATCH_SIZE]
            batch = Xtr[ix].copy()
            flip = rng.random(len(ix)) < 0.5
            batch[flip] = batch[flip, :, ::-1]
            loss = model.train_on_batch(batch[..., None], ytr[ix],
                                        sample_weight=class_weights[ytr[ix]].astype("float32"))
        auc = float(roc_auc_score(yva, scores(model, Xva)))
        history.append(dict(epoch=epoch, train_loss=float(loss), val_roc_auc=auc))
        print(f"{task} epoch {epoch}: val AUC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc, best_epoch, best_weights = auc, epoch, model.get_weights()
        elif epoch - best_epoch >= PATIENCE:
            break
    model.set_weights(best_weights)
    validation_scores = scores(model, Xva)
    output_dir = RESULTS / "improved"
    output_dir.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODELS) as scratch:
        folder = Path(scratch)
        model.export(str(folder/"saved"), verbose=False)
        converter = tf.lite.TFLiteConverter.from_saved_model(str(folder/"saved"))
        binary = converter.convert()
        from src.models.lite import LiteCNN
        exported = LiteCNN(binary).score(Xva)
        np.testing.assert_allclose(exported, validation_scores, rtol=2e-4, atol=2e-5)

        threshold = float(youden_threshold(yva, exported))
        if not np.isfinite(threshold):
            raise ValueError("No useful validation operating point; inspect the training data.")
        metadata = dict(task=task, dataset=tag, seed=SEED, best_epoch=best_epoch,
                        epochs_run=len(history), batch_size=BATCH_SIZE, patience=PATIENCE,
                        train_size=len(ytr), val_size=len(yva), tensorflow=tf.__version__,
                        threshold=threshold, split_file_md5=split_hash(tag),
                        model_sha256=hashlib.sha256(binary).hexdigest(),
                        validation=metrics(yva, exported, threshold))
        stem = f"improved_{task}"
        (folder/"weights").write_bytes(binary)
        (folder/"config").write_text(json.dumps(metadata, indent=2, allow_nan=False))
        (folder/"weights").replace(MODELS/f"{stem}.tflite")
        (folder/"config").replace(MODELS/f"{stem}.json")
    pd.DataFrame(history).to_csv(output_dir/f"{task}_training.csv", index=False)
    return metadata

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--epochs", type=int, help="Optional override for both tasks")
    args = ap.parse_args(argv)
    if args.epochs is not None and args.epochs < 1:
        ap.error("--epochs must be positive")
    for task in args.tasks:
        train(task, args.epochs or EPOCHS[task])


if __name__ == "__main__":
    main()
