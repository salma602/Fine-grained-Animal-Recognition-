"""Few-Shot Bird Matching helpers for the GUI. No training happens here.

This file only connects the Streamlit GUI to the existing few-shot pipeline
(src/segmentation/segmentation.py, feature_extraction.py, evaluation.py).
The steps are exactly the ones used in tests/test_individual.py:

    segment (bird class only) -> ResNet50 features -> ProtoNet embedding
    -> cosine similarity -> compare with models/bird_fewshot_segmentation/threshold.txt

Usage from a page:

    from gui.components import bird_fewshot_service as svc

    out = svc.compare_images(
        ("anchor.jpg", anchor_bytes),
        [("c1.jpg", c1_bytes), ("c2.jpg", c2_bytes)],
    )
    out["threshold"]                  # float, from threshold.txt
    out["anchor"]["segmented"]        # RGB array of the segmented anchor
    out["results"]                    # list sorted by similarity (highest first)
    out["results"][0]["similarity"]   # cosine similarity
    out["results"][0]["status"]       # "Potential Match" / "No Match"
    out["results"][0]["segmented"]    # RGB array
    out["results"][0]["bird_share"]   # share of pixels labelled "bird" (0-1)

Models are loaded once and cached by Streamlit.
"""
import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src.utils.config import PROJECT_ROOT

# ------------------------------------------------------------------
# Paths (same locations used by tests/test_individual.py)
# ------------------------------------------------------------------
FEWSHOT_DIR = Path(PROJECT_ROOT) / "models" / "bird_fewshot_segmentation"
WEIGHTS_DIR = FEWSHOT_DIR / "weights"

SEGMENTATION_MODEL_PATH = WEIGHTS_DIR / "partB_segmenter.keras"
EMBEDDING_MODEL_PATH = WEIGHTS_DIR / "predicted_segmented_protonet_embedding.keras"
THRESHOLD_PATH = FEWSHOT_DIR / "threshold.txt"

MATCH_LABEL = "Potential Match"
NO_MATCH_LABEL = "No Match"


# ------------------------------------------------------------------
# Availability and threshold
# ------------------------------------------------------------------

def missing_files():
    """Paths of required files that do not exist (empty list = all good)."""
    required = (SEGMENTATION_MODEL_PATH, EMBEDDING_MODEL_PATH, THRESHOLD_PATH)
    return [str(path) for path in required if not path.is_file()]


def models_available():
    return not missing_files()


def load_threshold():
    """Read the calibrated threshold (read each time, so a re-calibration is picked up)."""
    if not THRESHOLD_PATH.is_file():
        raise FileNotFoundError(f"Threshold file not found: {THRESHOLD_PATH}")
    return float(THRESHOLD_PATH.read_text().strip())


# ------------------------------------------------------------------
# Models (loaded once, cached by Streamlit)
# ------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading few-shot matching models...")
def _load_models(segmenter_mtime, embedding_mtime):
    """`*_mtime` are only part of the cache key, so replaced model files are reloaded."""
    # Imported here so the page can still open (and show a clear error)
    # if TensorFlow is not installed.
    from src.segmentation.segmentation import load_segmentation_model
    from src.segmentation.feature_extraction import load_feature_extractor
    from src.segmentation.evaluation import load_embedding_model

    return {
        "segmenter": load_segmentation_model(str(SEGMENTATION_MODEL_PATH)),
        "feature_extractor": load_feature_extractor(),
        "embedding_model": load_embedding_model(str(EMBEDDING_MODEL_PATH)),
    }


def get_models():
    missing = missing_files()
    if missing:
        raise FileNotFoundError("Missing required file(s): " + ", ".join(missing))
    return _load_models(
        os.path.getmtime(SEGMENTATION_MODEL_PATH),
        os.path.getmtime(EMBEDDING_MODEL_PATH),
    )


# ------------------------------------------------------------------
# Pipeline (mirrors tests/test_individual.py)
# ------------------------------------------------------------------

def decode_image(file_bytes, name="image"):
    """Bytes -> BGR array. imdecode behaves like cv2.imread (which the tests use)."""
    data = np.frombuffer(file_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Could not read image: {name}")
    return image_bgr


def embed_image(image_bgr, models):
    """Segment the bird and return (embedding, segmented_bgr, bird_share).

    Same steps as extract_image_embedding() in tests/test_individual.py.
    """
    from tensorflow.keras.applications.resnet50 import preprocess_input
    from src.segmentation.segmentation import (
        BIRD_CLASS,
        create_segmented_bird,
        predict_mask,
    )

    mask = predict_mask(image_bgr, models["segmenter"])
    segmented_bgr = create_segmented_bird(image_bgr, mask)
    bird_share = float((mask == BIRD_CLASS).sum()) / mask.size

    rgb = cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224))

    batch = np.expand_dims(resized.astype(np.float32), axis=0)
    batch = preprocess_input(batch)

    features = models["feature_extractor"].predict(batch, verbose=0)
    embedding = models["embedding_model"].predict(features, verbose=0)

    return embedding[0], segmented_bgr, bird_share


def cosine_similarity(embedding1, embedding2):
    """Cosine similarity between two embeddings (same as tests/test_individual.py)."""
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return float(np.dot(embedding1, embedding2) / (norm1 * norm2))


def compare_images(anchor, candidates, threshold=None):
    """Compare one anchor image with one or more candidate images.

    anchor:     (name, image_bytes)
    candidates: list of (name, image_bytes)
    threshold:  optional override; by default it is read from threshold.txt

    Returns a dict (see the module docstring). Candidates are sorted by
    similarity, highest first.
    """
    if not candidates:
        raise ValueError("At least one candidate image is required.")

    if threshold is None:
        threshold = load_threshold()

    models = get_models()

    anchor_name, anchor_bytes = anchor
    anchor_emb, anchor_seg, anchor_share = embed_image(
        decode_image(anchor_bytes, anchor_name), models
    )

    results = []
    for name, data in candidates:
        embedding, segmented_bgr, bird_share = embed_image(
            decode_image(data, name), models
        )
        similarity = cosine_similarity(anchor_emb, embedding)
        is_match = similarity >= threshold

        results.append({
            "name": name,
            "similarity": similarity,
            "is_match": is_match,
            "status": MATCH_LABEL if is_match else NO_MATCH_LABEL,
            "segmented": cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2RGB),
            "bird_share": bird_share,
        })

    results.sort(key=lambda item: item["similarity"], reverse=True)

    return {
        "threshold": threshold,
        "anchor": {
            "name": anchor_name,
            "segmented": cv2.cvtColor(anchor_seg, cv2.COLOR_BGR2RGB),
            "bird_share": anchor_share,
        },
        "results": results,
    }