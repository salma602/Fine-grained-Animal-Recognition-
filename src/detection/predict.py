"""Part C inference: Bird detection and bounding-box cropping.

BirdDetector.predict(image_bgr) returns the cropped bird image in OpenCV BGR
format (or the original image if no bird is detected above the confidence
threshold). It can be passed directly to AnimalPipeline(detector=...).
"""
import os

import cv2
from ultralytics import YOLO

from src.utils.config import load_config

_cache = {}


def _load_model(cfg):
    models_dir = cfg.get("models_dir", "models")
    dcfg = cfg.get("detection", {})
    model_file = dcfg.get("model_file", "detection/best_bird_detector.pt")
    path = os.path.join(models_dir, model_file)

    if path not in _cache:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Detection model not found: {path}. Run python -m src.detection.train first."
            )
        _cache[path] = YOLO(path)
    return _cache[path]


def detect_and_crop(image_bgr, cfg=None, model=None, return_box=False):
    """Detect the highest-confidence bird and return the cropped BGR image."""
    cfg = cfg or load_config()
    dcfg = cfg.get("detection", {})
    conf = dcfg.get("conf", 0.25)
    model = model or _load_model(cfg)

    if image_bgr is None:
        raise ValueError("Input image_bgr is None.")

    h, w = image_bgr.shape[:2]
    results = model.predict(source=image_bgr, conf=conf, verbose=False)
    res = results[0]

    # Crop detected bird with highest confidence
    if res.boxes is not None and len(res.boxes) > 0:
        best_idx = int(res.boxes.conf.argmax())
        x1, y1, x2, y2 = map(int, res.boxes.xyxy[best_idx].tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 > x1 and y2 > y1:
            cropped_bgr = image_bgr[y1:y2, x1:x2].copy()
            return (cropped_bgr, (x1, y1, x2, y2)) if return_box else cropped_bgr

    return (image_bgr, None) if return_box else image_bgr
    

def draw_detection(image_bgr, box, color=(0, 255, 0), thickness=3):
    """Return a copy of the image with the detected bird box drawn on it."""
    visualize = image_bgr.copy()
    if box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(visualize, (x1, y1), (x2, y2), color, thickness)
    return visualize




class BirdDetector:
    """Wrapper with a .predict(image_bgr) method, as AnimalPipeline expects."""

    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.model = None

    def predict(self, image_bgr):
        if self.model is None:
            self.model = _load_model(self.cfg)
        return detect_and_crop(image_bgr, self.cfg, self.model)
     
    def predict_with_box(self, image_bgr):
        """Return (cropped_bgr, (x1, y1, x2, y2) or None)."""
        if self.model is None:
            self.model = _load_model(self.cfg)
        return detect_and_crop(image_bgr, self.cfg, self.model, return_box=True)
