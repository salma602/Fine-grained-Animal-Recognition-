"""Part B data: 4-class segmentation labels.

Label map values:
    0 = background, 1 = bird, 2 = cat, 3 = dog

Each animal folder (Bird / Cat / Dog) has a foreground mask in its 'masks'
folder, with the same relative path as the image. Every image contains one
animal, so the label map is built by writing the animal's label wherever the
mask is foreground and 0 everywhere else.

This module does not import TensorFlow.
"""
import os
import random

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from src.utils.data_utils import find_mask, list_images

BACKGROUND, BIRD, CAT, DOG = 0, 1, 2, 3
CLASS_NAMES = ["background", "bird", "cat", "dog"]
NUM_CLASSES = len(CLASS_NAMES)
ANIMAL_TO_LABEL = {"Bird": BIRD, "Cat": CAT, "Dog": DOG}


def read_image_rgb(path, size):
    """Read an image, convert BGR -> RGB and resize to (size, size).

    Inference (predict.py) uses the same steps, so train and test inputs match.
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size))


def read_label_map(mask_path, animal, size):
    """Binary animal mask -> 4-class label map of shape (size, size)."""
    raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError(f"Could not read mask: {mask_path}")
    label = np.where(raw > 0, ANIMAL_TO_LABEL[animal], BACKGROUND).astype(np.uint8)
    return cv2.resize(label, (size, size), interpolation=cv2.INTER_NEAREST)


def _check_dataset_layout(dataset_dir):
    for animal in ANIMAL_TO_LABEL:
        images_dir = os.path.join(dataset_dir, animal, "images")
        if not os.path.isdir(images_dir):
            raise FileNotFoundError(
                f"Expected folder not found: {images_dir}\n"
                f"Put the dataset so that <project>/Data/{animal}/images and "
                f"<project>/Data/{animal}/masks exist (or change dataset_dir in "
                f"config/config.yaml)."
            )


def load_segmentation_dataset(cfg):
    """Load (image, label map) pairs for Bird, Cat and Dog and split them.

    Only images that have a mask are used. The split is stratified by animal
    and uses segmentation.val_split for validation; the rest is training.

    Returns a dict with X_train, y_train, X_val, y_val (uint8 arrays) and
    val_paths (image path for each validation sample).
    """
    scfg = cfg["segmentation"]
    size, seed = scfg["img_size"], cfg["seed"]
    max_per_class = scfg.get("max_per_class")

    _check_dataset_layout(cfg["dataset_dir"])

    entries = []  # (image_path, mask_path, animal)
    for animal in ANIMAL_TO_LABEL:
        pairs = list_images(cfg["dataset_dir"], animal, require_mask=True)
        random.Random(seed).shuffle(pairs)
        if max_per_class:
            pairs = pairs[:max_per_class]
        entries += [(img, find_mask(img), animal) for img, _ in pairs]
        print(f"{animal}: {len(pairs)} images with masks")

    if not entries:
        raise RuntimeError(
            f"No image/mask pairs found under {cfg['dataset_dir']}. "
            "Check that masks/ mirrors images/ with the same file names."
        )

    n = len(entries)
    X = np.zeros((n, size, size, 3), dtype=np.uint8)
    Y = np.zeros((n, size, size), dtype=np.uint8)
    for i, (img_path, mask_path, animal) in enumerate(entries):
        X[i] = read_image_rgb(img_path, size)
        Y[i] = read_label_map(mask_path, animal, size)

    strat = np.array([ANIMAL_TO_LABEL[a] for _, _, a in entries])
    idx = np.arange(n)
    tr_idx, va_idx = train_test_split(
        idx,
        test_size=scfg["val_split"],
        stratify=strat,
        random_state=seed,
    )

    print(f"Segmentation split -> train: {len(tr_idx)} | validation: {len(va_idx)}")

    return {
        "X_train": X[tr_idx],
        "y_train": Y[tr_idx],
        "X_val": X[va_idx],
        "y_val": Y[va_idx],
        "val_paths": [entries[i][0] for i in va_idx],
    }
