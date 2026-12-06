"""Rebuild the baseline crop arrays using the exact rows and boxes in the frozen manifests."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd

from src.data.config import IMG_SIZE, MODELS, PROCESSED, RAW, SPLITS
from src.data.face import normalize, to_gray
from src.models.train_baseline import TASKS, split_hash


def check_manifest(task):
    tag = TASKS[task]["tag"]
    info = json.loads((MODELS / f"baseline_{task}.json").read_text())
    if split_hash(tag) != info["split_file_md5"]:
        raise ValueError(f"{tag} manifest differs from the baseline. Restore the frozen CSV.")

def fetch_public_data(tag):
    handles = {"genki4k": "talhasar/genki4k", "fer2013": "msambare/fer2013"}
    root = RAW / tag
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "kaggle_download"
    if dest.exists():
        raise FileNotFoundError(f"Check the extracted Kaggle files under {dest}")
    url = f"https://www.kaggle.com/api/v1/datasets/download/{handles[tag]}"
    with TemporaryDirectory(dir=root) as scratch:
        temp = Path(scratch)
        archive = temp / "images.zip"
        with urlopen(url, timeout=90) as source, archive.open("wb") as output:
            shutil.copyfileobj(source, output)
        with ZipFile(archive) as zipped:
            images = [name for name in zipped.namelist() if name.lower().endswith((".jpg", ".jpeg", ".png"))]
            if not images:
                raise ValueError(f"No images in the archive for {tag}")
            zipped.extractall(temp / "images", images)
        (temp / "images").rename(dest)

def prepare(task, download=False):
    check_manifest(task)
    tag = TASKS[task]["tag"]
    target = PROCESSED / f"{tag}_{IMG_SIZE}.npz"
    if target.exists():
        return target
    frame = pd.read_csv(SPLITS / f"{tag}.csv")
    first = Path(frame.rel_path.iloc[0])
    matches = list((RAW / tag).rglob(first.name))
    if not matches and download:
        fetch_public_data(tag)
        matches = list((RAW / tag).rglob(first.name))
    roots = [p.parents[len(first.parts)-1] for p in matches if p.parts[-len(first.parts):] == first.parts]
    if len(roots) != 1:
        raise FileNotFoundError(f"Need the {tag} Kaggle data under {RAW/tag}, or the frozen {target.name}.")
    crops = np.zeros((len(frame), IMG_SIZE, IMG_SIZE), dtype='uint8')
    for i, row in enumerate(frame.itertuples(index=False)):
        if not row.keep:
            continue
        mode = cv2.IMREAD_GRAYSCALE if tag == "fer2013" else cv2.IMREAD_COLOR
        image = cv2.imread(str(roots[0] / row.rel_path), mode)
        if image is None or image.shape[:2] != (row.orig_h, row.orig_w):
            raise ValueError(f"Missing or wrong-sized image: {row.rel_path}")
        gray = to_gray(image)
        x, y, w, h = map(int, row.bbox.split())
        crops[i] = normalize(gray[y:y+h, x:x+w])
    PROCESSED.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp.npz")
    np.savez_compressed(temp, X=crops, image_id=frame.image_id.to_numpy(dtype=str))
    temp.replace(target)
    return target

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--download", action="store_true", help="Fetch missing public Kaggle data")
    args = parser.parse_args()
    for task_name in args.tasks:
        print(prepare(task_name, args.download), flush=True)
