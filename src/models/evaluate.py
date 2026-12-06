"""Compare the two frozen binary detectors on identical rows from each test manifest."""
import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from src.data.config import MODELS, RESULTS, SEED
from src.models.baseline import HOGBaseline
from src.models.frozen_crops import check_manifest
from src.models.lite import load_frozen
from src.models.train_baseline import TASKS, load, metrics, split_hash

OUT = RESULTS / "improved"


def example_figure(task, crops, rows):
    categories = [("True positive", 1, 1), ("True negative", 0, 0),
                  ("False positive", 0, 1), ("False negative", 1, 0)]
    fig, axes = plt.subplots(2, 4, figsize=(9, 5), layout="constrained")
    for col, (name, actual, predicted) in enumerate(categories):
        subset = rows[(rows.game_label == actual) & (rows.cnn_prediction == predicted)]
        examples = subset.sample(min(2, len(subset)), random_state=SEED)
        for ax in axes[:, col]:
            ax.axis("off")
        for ax, (idx, row) in zip(axes[:, col], examples.iterrows()):
            ax.imshow(crops[idx], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{name}\nScore {row.cnn_score:.2f}", fontsize=10)
    fig.suptitle(f"{task.replace('_', ' ')} · example CNN test predictions")
    fig.savefig(OUT / f"{task}_examples.png", dpi=140)
    plt.close(fig)

def evaluate_task(task):
    check_manifest(task)
    tag = TASKS[task]["tag"]
    cnn, config = load_frozen(task)
    if config["split_file_md5"] != split_hash(tag):
        raise ValueError(f"The CNN was trained on a different {tag} manifest.")
    baseline = HOGBaseline.load(MODELS / f"baseline_{task}")
    frame, crops = load(tag)
    is_test = frame.split.eq("test").to_numpy()
    crops = crops[is_test]
    rows = frame.loc[is_test, ["image_id", "raw_label", "game_label", "face_method"]].reset_index(drop=True)
    records = []
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), layout="constrained")
    labels = [TASKS[task]["neg"], TASKS[task]["pos"]]
    for (name, model, threshold), ax in zip([
        ("baseline", baseline, baseline.cfg.threshold),
        ("cnn", cnn, config["threshold"])], axes):
        scores = model.score(crops)
        predictions = (scores >= threshold).astype(int)
        rows[f"{name}_score"] = scores
        rows[f"{name}_prediction"] = predictions
        stats = metrics(rows.game_label.to_numpy(), scores, threshold)
        counts = stats.pop("confusion")
        records.append(dict(task=task, model=name, **stats, **counts))
        ConfusionMatrixDisplay.from_predictions(rows.game_label, predictions, labels=[0, 1],
            display_labels=labels, cmap="Blues", colorbar=False, ax=ax)
        ax.set_title("HOG baseline" if name == "baseline" else "Compact CNN")
    fig.suptitle(f"{task.replace('_', ' ')} · held-out test images")
    fig.savefig(OUT / f"{task}_confusion.png", dpi=140)
    plt.close(fig)
    rows.to_csv(OUT / f"{task}_test_predictions.csv", index=False)
    example_figure(task, crops, rows)
    return records

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs=2, choices=["baseline", "improved"], default=["baseline","improved"])
    args = parser.parse_args(argv)
    if set(args.models) != {"baseline", "improved"}:
        parser.error("Select both baseline and improved for the paired comparison.")
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(record for task in TASKS for record in evaluate_task(task))
    table.to_csv(OUT / "model_comparison.csv", index=False)
    print(table[["task", "model", "n", "accuracy", "balanced_accuracy", "false_alarm_rate", "fn"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
