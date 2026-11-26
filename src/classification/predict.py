"""Part A inference: returns 'Bird', 'Cat' or 'Dog'."""
import os
import cv2
import numpy as np
import tensorflow as tf

from src.utils.config import load_config

_model = None


def _get_model(cfg):
    global _model
    if _model is None:
        _model = tf.keras.models.load_model(
            os.path.join(cfg["models_dir"], cfg["classification"]["model_file"]))
    return _model


def classify_parent(image_bgr, cfg=None, return_probs=False):
    """
    Classify an image into Birds, Cats, or Dogs.

    Args:
        image_bgr: Image in OpenCV BGR format.
        cfg: Optional project configuration.
        return_probs: Whether to return class probabilities.

    Returns:
        Predicted class, optionally with probabilities.
    """
    cfg = cfg or load_config()
    classes = cfg["classification"]["classes"]

    img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (cfg["img_size"], cfg["img_size"]))[None].astype(np.float32)
    probs = _get_model(cfg).predict(img, verbose=0)[0]
    label = classes[int(probs.argmax())]
    return (label, dict(zip(classes, probs.tolist()))) if return_probs else label