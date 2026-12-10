"""Few-Shot Bird Matching for the GUI: a thin Streamlit wrapper.

All logic (segment -> ResNet50 -> ProtoNet embedding -> cosine similarity ->
threshold) lives in src/recognition/bird_matching.py and is shared with
scripts/individual_test.py. This file only adds what the GUI needs: Streamlit
model caching, uploaded bytes in, RGB images out.

    from gui.components import bird_fewshot_service as svc

    out = svc.compare_images(
        ("anchor.jpg", anchor_bytes),
        [("c1.jpg", c1_bytes), ("c2.jpg", c2_bytes)],
    )
    out["threshold"]                  # float, from threshold.txt
    out["best_match"]                 # most similar candidate name, or None
    out["anchor"]["segmented"]        # RGB array of the segmented anchor
    out["results"]                    # list sorted by similarity (highest first)
    out["results"][0]["similarity"], ["status"], ["segmented"] (RGB), ["bird_share"]
"""
import cv2
import streamlit as st

from src.recognition import bird_matching as core

# Re-exported so pages can keep using svc.<name>
missing_files = core.missing_files
load_threshold = core.load_threshold
decode_image = core.decode_image
cosine_similarity = core.cosine_similarity
MATCH_LABEL = core.MATCH_LABEL
NO_MATCH_LABEL = core.NO_MATCH_LABEL


def models_available():
    return not missing_files()


@st.cache_resource(show_spinner="Loading few-shot matching models...")
def _load_matcher(segmenter_file, segmenter_mtime, embedding_mtime):
    """The arguments are only the cache key: another segmenter or a replaced file is reloaded."""
    return core.BirdMatcher().load()


def get_matcher():
    missing = missing_files()
    if missing:
        raise FileNotFoundError("Missing required file(s): " + ", ".join(missing))
    segmenter_file = core.segmenter_model_path()      # the segmenter selected in the GUI
    return _load_matcher(
        str(segmenter_file),
        segmenter_file.stat().st_mtime,
        core.EMBEDDING_MODEL_PATH.stat().st_mtime,
    )


def _to_rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def compare_images(anchor, candidates, threshold=None):
    """anchor: (name, bytes); candidates: list of (name, bytes). Returns the dict above."""
    if not candidates:
        raise ValueError("At least one candidate image is required.")

    anchor_name, anchor_bytes = anchor
    out = get_matcher().compare(
        (anchor_name, decode_image(anchor_bytes, anchor_name)),
        [(name, decode_image(data, name)) for name, data in candidates],
        threshold=threshold,
    )

    out["anchor"]["segmented"] = _to_rgb(out["anchor"]["segmented"])
    for item in out["results"]:
        item["segmented"] = _to_rgb(item["segmented"])
    return out
