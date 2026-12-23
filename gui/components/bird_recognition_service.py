"""Bird Recognition page (segmentation-based): a thin Streamlit wrapper.

The logic is in src/recognition/bird_recognition.py. This file only caches the
models and converts PIL <-> OpenCV images.

    result = recognize_bird(pil_image)
    result["subclass"], result["similarity"]
    result["mask_color"]   # RGB coloured mask
    result["segmented"]    # RGB, bird pixels kept, background black
"""
import os

import cv2
import numpy as np
import streamlit as st

from gui.components.detection_service import detect_bird
from src.detection.predict import BirdDetector
from src.recognition import bird_recognition as core
from src.segmentation.postprocess import colorize

missing_files = core.missing_files


@st.cache_resource(show_spinner="Loading bird recognition models (the first run also builds the species prototypes)...")
def _load(segmenter_file, segmenter_mtime, embedding_mtime):
    """The arguments are only the cache key: another segmenter or a replaced file is reloaded."""
    return core.BirdSegmentationRecognizer().load()


@st.cache_resource(show_spinner="Loading detection-based recognition (the first run also builds the species prototypes)...")
def _load_detection(detector_mtime, embedding_mtime):
    """The arguments are only the cache key: a replaced model file is reloaded."""
    detector = BirdDetector()
    return core.load_detection_recognizer(lambda image: detector.predict(image)[0]["crop"])


def recognize_detected_bird(pil_image):
    missing = core.missing_detection_files()
    if missing:
        raise FileNotFoundError("; ".join(missing))

    detector_file, embedding_file, _ = core.detection_files()
    recognizer = _load_detection(os.path.getmtime(detector_file), os.path.getmtime(embedding_file))
    detection = detect_bird(pil_image)
    out = recognizer.predict(cv2.cvtColor(detection["crop"], cv2.COLOR_RGB2BGR))
    return {**out, "found": detection["found"], "vis": detection["vis"], "crop": detection["crop"]}


def recognize_bird(pil_image):
    missing = missing_files()
    if missing:
        raise FileNotFoundError("Missing: " + "; ".join(missing))

    segmenter_file = core.segmenter_model_path()      # the segmenter selected in the GUI
    recognizer = _load(
        str(segmenter_file),
        segmenter_file.stat().st_mtime,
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