"""Part C (Person 5) helpers for the GUI. No training happens here.

Other pages (e.g. Bird Recognition) can reuse the detector through this file:

    from gui.components.detection_service import detect_bird

    result = detect_bird(pil_image)     # PIL image in, dict out
    result["found"]       # True if a bird was detected
    result["box"]         # (x1, y1, x2, y2) or None
    result["vis"]         # RGB image with the detection box drawn
    result["crop"]        # RGB cropped bird (the full image if nothing was found)
    result["box_share"]   # box area / image area, or None
"""
import glob
import json
import os

import cv2
import numpy as np
import streamlit as st

from src.utils.config import PROJECT_ROOT, load_config
from src.detection.predict import BirdDetector, draw_detection

RESULTS_JSON = "partC_results.json"


# Model (prediction only)

def model_path():
    cfg = load_config()
    dcfg = cfg.get("detection", {})
    return os.path.join(cfg.get("models_dir", "models"),
                        dcfg.get("model_file", "detection/best_bird_detector.pt"))


def model_available():
    return os.path.exists(model_path())


@st.cache_resource(show_spinner="Loading detection model...")
def _load_detector(path, mtime):
    """`mtime` is only part of the cache key, so a re-trained model is reloaded."""
    from ultralytics import YOLO

    detector = BirdDetector(load_config())
    detector.model = YOLO(path)
    return detector


def detect_bird(pil_image):
    """Run the trained detector on a PIL image. Raises FileNotFoundError if there is no model."""
    path = model_path()
    if not os.path.exists(path):
        raise FileNotFoundError(f"Detection model not found: {path}")
    detector = _load_detector(path, os.path.getmtime(path))

    image_bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    det = detector.predict(image_bgr)[0]
    box = det["box"]

    box_share = None
    if box is not None:
        h, w = image_bgr.shape[:2]
        box_share = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)

    return {
        "found": box is not None,
        "box": box,
        "box_share": box_share,
        "vis": cv2.cvtColor(draw_detection(image_bgr, box), cv2.COLOR_BGR2RGB),
        "crop": cv2.cvtColor(det["crop"], cv2.COLOR_BGR2RGB),
    }


def encode_png(image_rgb):
    """PNG bytes (for a download button) from an RGB array."""
    ok, buf = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    return buf.tobytes() if ok else b""



# Saved results (plots, metrics, validation predictions)

def results_dirs():
    """Folders searched for Part C results, in order of preference."""
    dcfg = load_config().get("detection", {})
    return [
        os.path.join(PROJECT_ROOT, dcfg.get("output_dir", os.path.join("outputs", "detection"))),
        os.path.dirname(model_path()),
    ]


def find_artifact(name):
    for folder in results_dirs():
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    return None


def load_results():
    """Contents of partC_results.json, or None."""
    path = find_artifact(RESULTS_JSON)
    if path is None:
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def val_prediction_files():
    """(prediction image, ground-truth image or None) for every val_batch*_pred.jpg."""
    for folder in results_dirs():
        files = sorted(glob.glob(os.path.join(folder, "val_batch*_pred.jpg")))
        if files:
            pairs = []
            for pred in files:
                labels = pred.replace("_pred.jpg", "_labels.jpg")
                pairs.append((pred, labels if os.path.exists(labels) else None))
            return pairs
    return []
