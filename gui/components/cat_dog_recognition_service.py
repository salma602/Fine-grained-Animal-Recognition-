"""Cat / Dog Recognition page: a thin Streamlit wrapper (logic is in src/recognition/cat_dog_recognition.py).

    result = recognize_cat_dog(pil_image, segmented=True)
    result["subclass"], result["similarity"], result["animal"], result["top_k"]
    result["mask_color"], result["segmented"]      # only when segmented=True
"""
import os

import cv2
import numpy as np
import streamlit as st

from gui.components.segmentation_service import segment_image
from src.recognition import cat_dog_recognition as core


@st.cache_resource(show_spinner="Loading cat / dog recognition models...")
def _load(original_mtime, segmented_mtime):
    """`*_mtime` are only part of the cache key, so replaced model files are reloaded."""
    return core.CatDogRecognizer.from_files()


def _pretty(name):
    return name.replace("_", " ")


def recognize_cat_dog(pil_image, segmented):
    missing = core.missing_files(segmented=segmented)
    if missing:
        raise FileNotFoundError("Missing: " + "; ".join(missing))
    recognizer = _load(*(os.path.getmtime(core.model_path(k)) for k in ("original", "segmented")))

    result = {}
    if segmented:
        seg = segment_image(pil_image)                       # Part B (same transform the pipeline uses)
        if seg["animal"] not in ("cat", "dog"):
            raise ValueError(f"No cat or dog found in the image (segmenter saw: {seg['animal']}).")
        image_bgr = cv2.cvtColor(seg["segmented"], cv2.COLOR_RGB2BGR)
        out = recognizer.predict(image_bgr, parent=seg["animal"], segmented=True)
        result.update(mask_color=seg["mask_color"], segmented=seg["segmented"])
    else:
        image_bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
        out = recognizer.predict(image_bgr, segmented=False)

    result.update(
        animal=out["animal"],
        subclass=_pretty(out["subclass"]),
        similarity=out["similarity"],
        top_k=[(_pretty(n), p) for n, p in out["top_k"]],
    )
    return result
