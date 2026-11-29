"""Individual test logic: match an anchor bird image against N candidate images.

Pure logic, no GUI. Used by scripts/individual_test.py and by the Streamlit page
(through gui/components/bird_fewshot_service.py), so both give the same answer.

    segment (bird class only) -> ResNet50 features -> ProtoNet embedding
    -> subtract the mean prototype (mean centring) -> cosine similarity
    -> compare with models/bird_fewshot_segmentation/threshold.txt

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

from src.utils.config import PROJECT_ROOT, load_config

FEWSHOT_DIR = Path(PROJECT_ROOT) / "models" / "bird_fewshot_segmentation"
EMBEDDING_MODEL_PATH = FEWSHOT_DIR / "weights" / "predicted_segmented_protonet_embedding.keras"
THRESHOLD_PATH = FEWSHOT_DIR / "threshold.txt"
PROTOTYPES_PATH = FEWSHOT_DIR / "prototypes.npz"  # source of the mean embedding used for centring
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


def missing_files():
    """Paths of required files that do not exist (empty list = all good)."""
    required = (segmenter_model_path(), EMBEDDING_MODEL_PATH, THRESHOLD_PATH, PROTOTYPES_PATH)
    return [str(path) for path in required if not Path(path).is_file()]


def load_threshold():
    """Read the calibrated threshold (read on every call, so a re-calibration is picked up)."""
    if not THRESHOLD_PATH.is_file():
        raise FileNotFoundError(f"Threshold file not found: {THRESHOLD_PATH}")
    return float(THRESHOLD_PATH.read_text().strip())

def load_embedding_mean(expected_dim=None):
    """Mean of the species prototypes in prototypes.npz: the offset shared by all embeddings.

    Subtracted in BirdMatcher.embed(). threshold.txt must be calibrated with the same mean
    (scripts/calibrate_threshold.py does this automatically).
    """
    if not PROTOTYPES_PATH.is_file():
        raise FileNotFoundError(f"Prototypes file not found: {PROTOTYPES_PATH}")
    with np.load(PROTOTYPES_PATH, allow_pickle=False) as data:
        vectors = np.asarray(data["vectors"], dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[0] == 0 or not np.isfinite(vectors).all():
        raise ValueError(f"Unusable prototypes in {PROTOTYPES_PATH}: shape {vectors.shape}")
    if expected_dim is not None and vectors.shape[1] != expected_dim:
        raise ValueError(
            f"{PROTOTYPES_PATH} has {vectors.shape[1]}-d vectors but the embedding model "
            f"outputs {expected_dim}-d: the prototypes were built with a different model."
        )
    return vectors.mean(axis=0)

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
    """Segmenter + ResNet50 + ProtoNet embedding. Models load lazily, once."""

    def __init__(self, segmenter=None, feature_extractor=None, embedding_model=None):
        self.segmenter = segmenter
        self.feature_extractor = feature_extractor
        self.embedding_model = embedding_model
        self.embedding_mean = None  # mean prototype (centring offset), loaded in load()

    def load(self):
        missing = missing_files()
        if missing:
            raise FileNotFoundError("Missing required file(s): " + ", ".join(missing))

        from src.segmentation.segmentation import load_segmentation_model
        from src.segmentation.feature_extraction import load_feature_extractor
        from src.segmentation.evaluation import load_embedding_model

        if self.segmenter is None:
            self.segmenter = load_segmentation_model(str(segmenter_model_path()))
        if self.feature_extractor is None:
            self.feature_extractor = load_feature_extractor()
        if self.embedding_model is None:
            self.embedding_model = load_embedding_model(str(EMBEDDING_MODEL_PATH))
        if self.embedding_mean is None:
            self.embedding_mean = load_embedding_mean(self.embedding_model.output_shape[-1])
        return self

    def _ensure_loaded(self):
        if None in (self.segmenter, self.feature_extractor, self.embedding_model) or self.embedding_mean is None:
           self.load()

    def embed(self, image_bgr):
        """Return (embedding, segmented_bgr, bird_share) for one BGR image."""
        self._ensure_loaded()
        from tensorflow.keras.applications.resnet50 import preprocess_input
        from src.segmentation.segmentation import (
            BIRD_CLASS, create_segmented_bird, predict_mask,
        )

        mask = predict_mask(image_bgr, self.segmenter)
        segmented = create_segmented_bird(image_bgr, mask)
        bird_share = float((mask == BIRD_CLASS).sum()) / mask.size

        rgb = cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB)
        batch = cv2.resize(rgb, (224, 224)).astype(np.float32)[None]
        features = self.feature_extractor.predict(preprocess_input(batch), verbose=0)
        embedding = self.embedding_model.predict(features, verbose=0)[0]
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
