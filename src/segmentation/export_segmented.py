"""Run the trained segmenter on every Bird, Cat and Dog image.

For each image it writes two PNGs, using the dataset's folder structure:
    <output_dir>/masks/<Animal>/<subclass>/<name>.png      predicted label map (0-3)
    <output_dir>/segmented/<Animal>/<subclass>/<name>.png  original pixels, black background

The segmented folder is the input for Person 4 (segmented bird few-shot) and
for Team 1 (segmented cat/dog recognition). Output paths are relative to the
project root and set by segmentation.output_dir in config.yaml.

Run from the project root:
    python -m src.segmentation.export_segmented
"""
import json
import os
import sys

import cv2

from src.utils.config import PROJECT_ROOT, load_config
from src.utils.data_utils import list_images
from src.segmentation.dataset import ANIMAL_TO_LABEL, CLASS_NAMES
from src.segmentation.postprocess import dominant_animal_label, segment_animal
from src.segmentation.predict import AnimalSegmenter


def _write(path, image):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, image)


def main(config_path=None):
    cfg = load_config(config_path)
    out_root = os.path.join(PROJECT_ROOT, cfg["segmentation"]["output_dir"])
    segmenter = AnimalSegmenter(cfg)

    summary = {"classes": CLASS_NAMES, "animals": {}}

    for animal, label in ANIMAL_TO_LABEL.items():
        items = list_images(cfg["dataset_dir"], animal)
        done = skipped = mismatch = 0

        for img_path, subclass in items:
            image = cv2.imread(img_path)
            if image is None:
                skipped += 1
                continue

            mask = segmenter.predict(image)
            if dominant_animal_label(mask) != label:
                mismatch += 1  # the predicted animal differs from the folder name

            name = os.path.splitext(os.path.basename(img_path))[0] + ".png"
            rel = os.path.join(animal, subclass, name)
            _write(os.path.join(out_root, "masks", rel), mask)
            _write(os.path.join(out_root, "segmented", rel), segment_animal(image, mask))
            done += 1

        summary["animals"][animal] = {
            "images_processed": done,
            "images_unreadable": skipped,
            "predicted_animal_differs_from_folder": mismatch,
        }
        print(f"{animal}: {done} processed, {mismatch} with a different predicted animal")

    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, "export_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Masks and segmented images written to:", out_root)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
