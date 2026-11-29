"""Bird Recognition page (segmentation-based): a thin Streamlit wrapper.

The logic is in src/recognition/bird_recognition.py. This file only caches the
models and converts PIL <-> OpenCV images.

    result = recognize_bird(pil_image)
    result["subclass"], result["similarity"]
    result["mask_color"]   # RGB coloured mask
    result["segmented"]    # RGB, bird pixels kept, background black
"""
import cv2
import numpy as np
import streamlit as st

from src.recognition import bird_recognition as core
from src.segmentation.postprocess import colorize

missing_files = core.missing_files


@st.cache_resource(show_spinner="Loading bird recognition models (the first run also builds the species prototypes)...")
def _load(segmenter_mtime, embedding_mtime):
    """`*_mtime` are only part of the cache key, so replaced model files are reloaded."""
    return core.BirdSegmentationRecognizer().load()


def recognize_bird(pil_image):
    missing = missing_files()
    if missing:
        raise FileNotFoundError("Missing: " + "; ".join(missing))

    recognizer = _load(
        core.segmenter_model_path().stat().st_mtime,
        core.EMBEDDING_MODEL_PATH.stat().st_mtime,
    )
    image_bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    out = recognizer.recognize(image_bgr)
    return {
        "subclass": out["subclass"],
        "similarity": out["similarity"],
        "mask_color": cv2.cvtColor(colorize(out["mask"]), cv2.COLOR_BGR2RGB),
        "segmented": cv2.cvtColor(out["segmented"], cv2.COLOR_BGR2RGB),
    }
