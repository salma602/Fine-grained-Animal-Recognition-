"""Part B inference.

AnimalSegmenter.predict(image_bgr) returns a label map (H, W) at the original
image size: 0 background, 1 bird, 2 cat, 3 dog. It can be passed directly to
AnimalPipeline(segmenter=...), together with
postprocess.segmentation_transform as segmentation_transform=...
"""
import os

import cv2
import numpy as np

import tensorflow as tf

from src.utils.config import load_config
from src.utils.model_paths import segmenter_path  # noqa: F401  (TF-free; re-exported here)
from src.segmentation.loading import load_segmenter_model
from src.segmentation.model import SparseCEDiceLoss  # noqa: F401  (registers the loss for load_model)

_cache = {}


def _load_model(cfg):
    path = segmenter_path(cfg)
    if path not in _cache:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Segmentation model not found: {path}. Run python -m src.segmentation.train first.")
        _cache[path] = load_segmenter_model(path)  # inference only
    return _cache[path]


def predict_mask(image_bgr, cfg=None, model=None):
    """Predict the 4-class label map for one BGR image (OpenCV format)."""
    cfg = cfg or load_config()
    size = cfg["segmentation"]["img_size"]
    model = model or _load_model(cfg)

    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    x = cv2.resize(rgb, (size, size)).astype(np.float32)[None]

    probs = model.predict(x, verbose=0)[0]
    label = probs.argmax(axis=-1).astype(np.uint8)
    return cv2.resize(label, (w, h), interpolation=cv2.INTER_NEAREST)


class AnimalSegmenter:
    """Wrapper with a .predict(image) method, as AnimalPipeline expects."""

    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.model = None
        self._loaded_from = None

    def predict(self, image_bgr):
        # Follows the active segmenter (src.utils.model_paths): a model loaded here is
        # replaced when another one is selected. A model assigned to .model by hand is kept.
        path = segmenter_path(self.cfg)
        if self.model is None or (self._loaded_from is not None and self._loaded_from != path):
            self.model = _load_model(self.cfg)
            self._loaded_from = path
        return predict_mask(image_bgr, self.cfg, self.model)
