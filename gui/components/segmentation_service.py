"""Part B (Person 3) helpers for the GUI. No training happens here.

Other pages can reuse the segmentation model through this file:

    from gui.components.segmentation_service import segment_image

    result = segment_image(pil_image)      # PIL image in, dict out
    result["mask"]        # (H, W) label map: 0 background, 1 bird, 2 cat, 3 dog
    result["segmented"]   # RGB image, animal pixels kept, background black
    result["overlay"]     # RGB image with the coloured mask on top
    result["animal"]      # "bird" / "cat" / "dog" / None

The model is loaded once from models/ (segmentation.model_file in config.yaml)
and cached by Streamlit. Plots, metrics and validation masks are read from
outputs/segmentation/ (or from models/segmentation/ as a fallback).
"""
import glob
import json
import os

import cv2
import numpy as np
import streamlit as st

from src.utils.config import PROJECT_ROOT, load_config
from src.utils.data_utils import list_images
from src.segmentation.dataset import (
    ANIMAL_TO_LABEL, CLASS_NAMES, read_image_rgb, read_label_map,
)
from src.segmentation.postprocess import (
    COLORS_BGR, colorize, dominant_animal_label, overlay, segment_animal,
)

RESULTS_JSON = "partB_results.json"
METRICS_PLOT = "partB_metrics.png"
VAL_PLOT = "partB_val_predictions.png"
VAL_MASKS_DIR = "val_predicted_masks"

# RGB colours for the legend (the mask colours in postprocess.py are BGR)
CLASS_COLORS_RGB = {
    CLASS_NAMES[lbl]: tuple(reversed(bgr)) for lbl, bgr in COLORS_BGR.items()
}


# ------------------------------------------------------------------
# Model (prediction only)
# ------------------------------------------------------------------

def model_path():
    from src.utils.model_paths import segmenter_path
    return segmenter_path(load_config())       # the segmenter selected in the GUI picker


def model_label():
    from src.utils.model_paths import segmenter_label
    return segmenter_label(load_config())


def is_default_model():
    from src.utils.model_paths import DEFAULT_KEY, active_segmenter_key
    return active_segmenter_key(load_config()) == DEFAULT_KEY


def model_available():
    return os.path.exists(model_path())


@st.cache_resource(show_spinner="Loading segmentation model...")
def _load_segmenter(path, mtime):
    """`mtime` is only part of the cache key, so a re-trained model is reloaded."""
    from src.segmentation.loading import load_segmenter_model
    from src.segmentation.model import SparseCEDiceLoss  # noqa: F401  (registers the loss)
    from src.segmentation.predict import AnimalSegmenter

    segmenter = AnimalSegmenter(load_config())
    segmenter.model = load_segmenter_model(path)
    return segmenter


def _rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def build_result(image_bgr, mask):
    """Everything the GUI shows for one predicted label map (no TensorFlow needed)."""
    label = dominant_animal_label(mask)
    shares = {
        name: float((mask == i).sum()) / mask.size
        for i, name in enumerate(CLASS_NAMES)
    }
    return {
        "mask": mask,
        "label": label,
        "animal": CLASS_NAMES[label] if label is not None else None,
        "shares": shares,
        "overlay": _rgb(overlay(image_bgr, mask)),
        "mask_color": _rgb(colorize(mask)),
        "segmented": _rgb(segment_animal(image_bgr, mask)),
    }


def segment_image(pil_image):
    """Run the trained segmenter on a PIL image. Raises FileNotFoundError if there is no model."""
    path = model_path()
    if not os.path.exists(path):
        raise FileNotFoundError(f"Segmentation model not found: {path}")
    segmenter = _load_segmenter(path, os.path.getmtime(path))

    image_bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    return build_result(image_bgr, segmenter.predict(image_bgr))


def encode_png(image, rgb=False):
    """PNG bytes for a download button. Set rgb=True for RGB arrays."""
    if rgb:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", image)
    return buf.tobytes() if ok else b""


# ------------------------------------------------------------------
# Saved results (plots, metrics, validation masks)
# ------------------------------------------------------------------

def results_dir():
    """Folder with the selected model's metrics, plots and validation masks."""
    from src.utils.model_paths import segmenter_output_dir
    return os.path.join(PROJECT_ROOT, segmenter_output_dir(load_config()))


def results_dirs():
    """Folders searched for the selected model's results, in order of preference.

    models/segmentation/ is only a fallback for the default model: the other models
    must not show its metrics.
    """
    folders = [results_dir()]
    if is_default_model():
        folders.append(os.path.dirname(model_path()))
    return folders


def find_artifact(name):
    for folder in results_dirs():
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    return None


def load_results():
    """Contents of partB_results.json, or None."""
    path = find_artifact(RESULTS_JSON)
    if path is None:
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def val_masks_dir():
    for folder in results_dirs():
        path = os.path.join(folder, VAL_MASKS_DIR)
        if os.path.isdir(path) and glob.glob(os.path.join(path, "*.png")):
            return path
    return None


def dataset_index(dataset_dir):
    """stem -> (image_path, mask_path, animal) for every image that has a mask.

    Validation masks are saved by file stem only, so a stem that appears in
    more than one place is dropped instead of risking a wrong match.
    """
    from src.utils.data_utils import find_mask

    index, ambiguous = {}, set()
    for animal in ANIMAL_TO_LABEL:
        try:
            items = list_images(dataset_dir, animal, require_mask=True)
        except (FileNotFoundError, NotADirectoryError):
            continue
        for img_path, _ in items:
            stem = os.path.splitext(os.path.basename(img_path))[0]
            if stem in index:
                ambiguous.add(stem)
            index[stem] = (img_path, find_mask(img_path), animal)
    for stem in ambiguous:
        index.pop(stem, None)
    return index


def animal_iou(gt, pred, label):
    inter = int(((gt == label) & (pred == label)).sum())
    union = int(((gt == label) | (pred == label)).sum())
    return inter / union if union else None


def collect_val_samples(masks_dir, dataset_dir):
    """One entry per predicted validation mask.

    If the original dataset is on this machine, each entry also gets the image
    path, the ground-truth path and the IoU of the animal class.
    """
    index = dataset_index(dataset_dir)
    samples = []
    for path in sorted(glob.glob(os.path.join(masks_dir, "*.png"))):
        pred = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if pred is None:
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        label = dominant_animal_label(pred)
        sample = {
            "name": stem,
            "pred_path": path,
            "pred_animal": CLASS_NAMES[label] if label is not None else "none",
            "true_animal": None,
            "image_path": None,
            "gt_path": None,
            "iou": None,
        }
        if stem in index:
            img_path, gt_path, animal = index[stem]
            true_label = ANIMAL_TO_LABEL[animal]
            gt = read_label_map(gt_path, animal, pred.shape[0])
            sample.update(
                true_animal=CLASS_NAMES[true_label],
                image_path=img_path,
                gt_path=gt_path,
                iou=animal_iou(gt, pred, true_label),
            )
        samples.append(sample)
    return samples


@st.cache_data(show_spinner="Reading validation masks...")
def cached_val_samples(masks_dir, dataset_dir, token):
    """`token` (file count + newest mtime) refreshes the cache when masks change."""
    return collect_val_samples(masks_dir, dataset_dir)


def val_masks_token(masks_dir):
    files = glob.glob(os.path.join(masks_dir, "*.png"))
    newest = max((os.path.getmtime(f) for f in files), default=0)
    return f"{len(files)}-{newest}"


def load_val_triplet(sample):
    """(image, ground truth overlay, prediction overlay) as RGB arrays for one sample.

    The image and ground truth are None when the dataset is not available.
    """
    pred = cv2.imread(sample["pred_path"], cv2.IMREAD_GRAYSCALE)
    size = pred.shape[0]
    if sample["image_path"] is None:
        return None, None, _rgb(colorize(pred))

    image_rgb = read_image_rgb(sample["image_path"], size)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    animal = sample["true_animal"].capitalize()
    gt = read_label_map(sample["gt_path"], animal, size)
    return image_rgb, _rgb(overlay(image_bgr, gt)), _rgb(overlay(image_bgr, pred))
