
"""Part A data: Bird / Cat / Dog images + 70/15/15 train/validation/test split."""

import random
import numpy as np
from sklearn.model_selection import train_test_split

from src.utils.data_utils import list_images, load_image


def load_parent_dataset(cfg):
    classes = cfg["classification"]["classes"]
    max_per_class = cfg["classification"]["max_per_class"]
    seed, img_size = cfg["seed"], cfg["img_size"]

    paths, labels = [], []

    for ci, animal in enumerate(classes):
        items = list_images(cfg["dataset_dir"], animal)
        random.Random(seed).shuffle(items)

        if max_per_class:
            items = items[:max_per_class]

        paths += [p for p, _ in items]
        labels += [ci] * len(items)

        print(animal, len(items), "images")

    X = np.array([load_image(p, img_size) for p in paths], dtype=np.uint8)
    y = np.array(labels)

    train_split = cfg["classification"]["train_split"]
    val_split = cfg["classification"]["val_split"]
    test_split = cfg["classification"]["test_split"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=1 - train_split,
        stratify=y,
        random_state=seed
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=test_split / (val_split + test_split),
        stratify=y_temp,
        random_state=seed
    )

    print(
        f"Train: {len(X_train)} | "
        f"Validation: {len(X_val)} | "
        f"Test: {len(X_test)}"
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
