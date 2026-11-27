"""Tests for Part B (Person 3) that do not need TensorFlow or the real dataset.

Run from the project root:
    python -m pytest tests/test_segmentation.py
or:
    python tests/test_segmentation.py
"""
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.segmentation.dataset import (  # noqa: E402
    BACKGROUND, BIRD, CAT, DOG, load_segmentation_dataset, read_label_map,
)
from src.segmentation.metrics import add_confusion, new_confusion, summarize  # noqa: E402
from src.segmentation.postprocess import (  # noqa: E402
    dominant_animal_label, segment_animal, segmentation_transform,
)


def _write_png(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, arr)


# ------------------------------------------------------------------
# Label maps
# ------------------------------------------------------------------

def test_label_map_uses_animal_label_inside_mask():
    with tempfile.TemporaryDirectory() as tmp:
        mask = np.zeros((20, 20), np.uint8)
        mask[5:15, 5:15] = 255
        path = os.path.join(tmp, "m.png")
        _write_png(path, mask)

        bird = read_label_map(path, "Bird", 20)
        cat = read_label_map(path, "Cat", 20)

        assert set(np.unique(bird)) == {BACKGROUND, BIRD}
        assert bird[10, 10] == BIRD and bird[0, 0] == BACKGROUND
        assert cat[10, 10] == CAT
        assert (bird == BIRD).sum() == 100


def test_label_map_is_resized_with_nearest_neighbour():
    with tempfile.TemporaryDirectory() as tmp:
        mask = np.zeros((10, 10), np.uint8)
        mask[:, :5] = 255
        path = os.path.join(tmp, "m.png")
        _write_png(path, mask)
        out = read_label_map(path, "Dog", 40)
        assert set(np.unique(out)) == {BACKGROUND, DOG}  # no interpolated values


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------

def test_metrics_perfect_prediction():
    y = np.array([[0, 1], [2, 3]])
    cm = add_confusion(new_confusion(4), y, y)
    m = summarize(cm, ["background", "bird", "cat", "dog"])
    assert m["pixel_accuracy"] == 1.0
    assert m["mean_iou"] == 1.0
    assert m["mean_dice"] == 1.0


def test_metrics_known_values():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    cm = add_confusion(new_confusion(2), y_true, y_pred)
    m = summarize(cm, ["background", "bird"])

    # background: TP=1, FP=0, FN=1 -> IoU 1/2, Dice 2/3
    # bird:       TP=2, FP=1, FN=0 -> IoU 2/3, Dice 4/5
    assert np.isclose(m["per_class"]["background"]["iou"], 0.5)
    assert np.isclose(m["per_class"]["background"]["dice"], 2 / 3)
    assert np.isclose(m["per_class"]["bird"]["iou"], 2 / 3)
    assert np.isclose(m["per_class"]["bird"]["dice"], 4 / 5)
    assert np.isclose(m["pixel_accuracy"], 0.75)
    assert np.isclose(m["foreground_mean_iou"], 2 / 3)


def test_confusion_accumulates_over_batches():
    cm = new_confusion(3)
    add_confusion(cm, np.array([0, 1]), np.array([0, 1]))
    add_confusion(cm, np.array([2]), np.array([0]))
    assert cm.sum() == 3
    assert cm[2, 0] == 1


# ------------------------------------------------------------------
# Post-processing (segmented images)
# ------------------------------------------------------------------

def test_segment_keeps_bird_pixels_and_blacks_out_the_rest():
    rng = np.random.RandomState(0)
    image = rng.randint(1, 255, (30, 40, 3), dtype=np.uint8)  # no zero pixels
    mask = np.zeros((30, 40), np.uint8)
    mask[10:20, 15:25] = BIRD

    out = segment_animal(image, mask, label=BIRD)

    assert out.shape == image.shape
    assert np.array_equal(out[10:20, 15:25], image[10:20, 15:25])
    outside = np.ones((30, 40), bool)
    outside[10:20, 15:25] = False
    assert np.all(out[outside] == 0)


def test_segmentation_transform_uses_dominant_animal():
    image = np.full((10, 10, 3), 200, np.uint8)
    mask = np.zeros((10, 10), np.uint8)
    mask[0:2, :] = BIRD      # 20 bird pixels
    mask[2:8, 0:5] = CAT     # 30 cat pixels -> dominant
    out = segmentation_transform(image, mask)
    assert np.all(out[2:8, 0:5] == 200)
    assert np.all(out[0:2, :] == 0)  # bird pixels are not kept when cat dominates


def test_dominant_label_handles_empty_mask():
    assert dominant_animal_label(np.zeros((4, 4), np.uint8)) is None
    empty = segment_animal(np.ones((4, 4, 3), np.uint8), np.zeros((4, 4), np.uint8))
    assert np.all(empty == 0)


# ------------------------------------------------------------------
# Dataset loading and split (synthetic folder tree)
# ------------------------------------------------------------------

def _make_fake_dataset(root):
    """Bird/Cat/Dog with images and masks. One Dog image has no mask and must be skipped."""
    for animal, n in (("Bird", 4), ("Cat", 4), ("Dog", 4)):
        for i in range(n):
            img = np.random.RandomState(i).randint(0, 255, (24, 32, 3), dtype=np.uint8)
            mask = np.zeros((24, 32), np.uint8)
            mask[4:20, 4:20] = 255
            sub = "sub_a" if i % 2 == 0 else "sub_b"
            _write_png(os.path.join(root, animal, "images", sub, f"{animal}_{i}.png"), img)
            _write_png(os.path.join(root, animal, "masks", sub, f"{animal}_{i}.png"), mask)
    # image without a mask
    _write_png(os.path.join(root, "Dog", "images", "sub_a", "no_mask.png"),
               np.zeros((24, 32, 3), np.uint8))


def test_dataset_split_and_labels():
    with tempfile.TemporaryDirectory() as tmp:
        _make_fake_dataset(tmp)
        cfg = {
            "dataset_dir": tmp,
            "seed": 42,
            "segmentation": {"img_size": 32, "max_per_class": None, "val_split": 0.25},
        }
        data = load_segmentation_dataset(cfg)

        total = len(data["X_train"]) + len(data["X_val"])
        assert total == 12  # the image without a mask is excluded
        assert len(data["X_val"]) == 3  # 25% of 12
        assert data["X_train"].shape[1:] == (32, 32, 3)
        assert data["y_train"].shape[1:] == (32, 32)
        assert data["X_train"].dtype == np.uint8 and data["y_train"].dtype == np.uint8

        all_labels = set(np.unique(np.concatenate([data["y_train"], data["y_val"]])))
        assert all_labels == {BACKGROUND, BIRD, CAT, DOG}
        assert not any("no_mask" in p for p in data["val_paths"])


def test_missing_dataset_gives_clear_error():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = {"dataset_dir": tmp, "seed": 1,
               "segmentation": {"img_size": 32, "val_split": 0.2}}
        try:
            load_segmentation_dataset(cfg)
        except FileNotFoundError as e:
            assert "Data" in str(e)
        else:
            raise AssertionError("expected FileNotFoundError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: passed")
    print("\nAll segmentation tests passed.")
