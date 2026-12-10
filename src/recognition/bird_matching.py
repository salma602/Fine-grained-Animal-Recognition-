"""Individual test logic: match an anchor bird image against N candidate images.

Pure logic, no GUI. Used by scripts/individual_test.py and by the Streamlit page
(through gui/components/bird_fewshot_service.py), so both give the same answer.

        segment (bird class only) -> from-scratch CNN embedding (no pretrained weights)
    -> subtract the mean embedding of the training species (mean centring)
    -> cosine similarity -> compare with models/bird_fewshot_scratch/threshold.txt

    matcher = BirdMatcher()
    out = matcher.compare(anchor_bgr, [("c1.jpg", img1), ("c2.jpg", img2)])
    out["best_match"]    # name of the most similar candidate, or None ("no match")
    out["results"]       # sorted by similarity, highest first

TensorFlow is imported only when the models are first loaded.
"""
import os
from pathlib import Path

import cv2
import numpy as np

from src.recognition.scratch_embedding import (
    SCRATCH_DIR, SCRATCH_MODEL_PATH, embed_segmented, load_scratch_model,
)
from src.utils.config import PROJECT_ROOT, load_config

# Required model: trained from scratch (no pretrained weights). The earlier ResNet50-based model
# (models/bird_fewshot_segmentation/) is kept only as a separate experimental model.
FEWSHOT_DIR = SCRATCH_DIR
EMBEDDING_MODEL_PATH = SCRATCH_MODEL_PATH
THRESHOLD_PATH = FEWSHOT_DIR / "threshold.txt"
PROTOTYPES_PATH = FEWSHOT_DIR / "prototypes.npz"
MEAN_PATH = FEWSHOT_DIR / "embedding_mean.npz"  # mean of the TRAINING species' prototypes, used for centring
MATCH_LABEL = "Potential Match"
NO_MATCH_LABEL = "No Match"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ------------------------------------------------------------------
# Paths, threshold, images
# ------------------------------------------------------------------

def segmenter_model_path():
    """The U-Net segmenter used everywhere (see segmenter_path in src/utils/model_paths.py)."""
    from src.utils.model_paths import segmenter_path
    return Path(segmenter_path(load_config()))


def missing_model_files():
    """Model files needed to compute embeddings (the threshold is not needed for that)."""
    required = (segmenter_model_path(), EMBEDDING_MODEL_PATH, MEAN_PATH)
    return [str(path) for path in required if not Path(path).is_file()]


def missing_files():
    """Paths of required files that do not exist (empty list = all good)."""
    required = (segmenter_model_path(), EMBEDDING_MODEL_PATH, MEAN_PATH, THRESHOLD_PATH)
    return [str(path) for path in required if not Path(path).is_file()]

def load_threshold():
    """Read the calibrated threshold (read on every call, so a re-calibration is picked up)."""
    if not THRESHOLD_PATH.is_file():
        raise FileNotFoundError(f"Threshold file not found: {THRESHOLD_PATH}")
    return float(THRESHOLD_PATH.read_text().strip())

def load_embedding_mean(expected_dim=None):
    """Mean embedding of the TRAINING species (embedding_mean.npz, built by scripts/build_scratch_prototypes.py).

    Subtracted in BirdMatcher.embed(). threshold.txt must be calibrated with the same mean
    (scripts/calibrate_threshold.py does this automatically).
    """
    if not MEAN_PATH.is_file():
        raise FileNotFoundError(f"Mean embedding file not found: {MEAN_PATH}")
    with np.load(MEAN_PATH, allow_pickle=False) as data:
        mean = np.asarray(data["mean"], dtype=np.float64)
    if mean.ndim != 1 or not np.isfinite(mean).all():
        raise ValueError(f"Unusable mean embedding in {MEAN_PATH}: shape {mean.shape}")
    if expected_dim is not None and mean.shape[0] != expected_dim:
        raise ValueError(
            f"{MEAN_PATH} has {mean.shape[0]}-d vector but the embedding model "
            f"outputs {expected_dim}-d: the mean was built with a different model."
        )
    return mean

def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def decode_image(file_bytes, name="image"):
    """Bytes -> BGR array (same result as cv2.imread on the saved file)."""
    image = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {name}")
    return image


def list_image_files(folder):
    return sorted(
        p for p in Path(folder).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def cosine_similarity(embedding1, embedding2):
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(embedding1, embedding2) / (norm1 * norm2))


# ------------------------------------------------------------------
# Matcher
# ------------------------------------------------------------------

class BirdMatcher:
    """Segmenter + from-scratch CNN embedding. Models load lazily, once."""

    def __init__(self, segmenter=None, embedding_model=None):
        self.segmenter = segmenter
        self.embedding_model = embedding_model
        self.embedding_mean = None  # mean embedding of the training species (centring offset), set in load()

    def load(self):
        missing = missing_model_files()
        if missing:
            raise FileNotFoundError("Missing required file(s): " + ", ".join(missing))

        from src.segmentation.segmentation import load_segmentation_model

        if self.segmenter is None:
            self.segmenter = load_segmentation_model(str(segmenter_model_path()))
        if self.embedding_model is None:
            self.embedding_model = load_scratch_model(EMBEDDING_MODEL_PATH)
        if self.embedding_mean is None:
            self.embedding_mean = load_embedding_mean(self.embedding_model.output_shape[-1])
        return self

    def _ensure_loaded(self):
        if None in (self.segmenter, self.embedding_model) or self.embedding_mean is None:
            self.load()

    def embed(self, image_bgr):
        """Return (embedding, segmented_bgr, bird_share) for one BGR image."""
        self._ensure_loaded()
        from src.segmentation.segmentation import (
            BIRD_CLASS, create_segmented_bird, predict_mask,
        )

        mask = predict_mask(image_bgr, self.segmenter)
        segmented = create_segmented_bird(image_bgr, mask)
        bird_share = float((mask == BIRD_CLASS).sum()) / mask.size

        embedding = embed_segmented(self.embedding_model, segmented)
        return embedding - self.embedding_mean, segmented, bird_share

    def compare(self, anchor, candidates, threshold=None):
        """Compare one anchor with N candidates.

        anchor:     (name, image_bgr)
        candidates: list of (name, image_bgr)
        threshold:  optional override; default is threshold.txt

        Candidates are sorted by similarity (highest first). `best_match` is
        the most similar candidate if its similarity reaches the threshold,
        otherwise None (the anchor is not similar to any candidate).
        """
        if not candidates:
            raise ValueError("At least one candidate image is required.")
        if threshold is None:
            threshold = load_threshold()

        anchor_name, anchor_image = anchor
        anchor_emb, anchor_seg, anchor_share = self.embed(anchor_image)

        results = []
        for name, image in candidates:
            embedding, segmented, bird_share = self.embed(image)
            similarity = cosine_similarity(anchor_emb, embedding)
            is_match = similarity >= threshold
            results.append({
                "name": name,
                "similarity": similarity,
                "is_match": is_match,
                "status": MATCH_LABEL if is_match else NO_MATCH_LABEL,
                "segmented": segmented,       # BGR
                "bird_share": bird_share,
            })

        results.sort(key=lambda item: item["similarity"], reverse=True)
        best = results[0] if results[0]["is_match"] else None

        return {
            "threshold": threshold,
            "anchor": {"name": anchor_name, "segmented": anchor_seg, "bird_share": anchor_share},
            "results": results,
            "best_match": best["name"] if best else None,
        }
