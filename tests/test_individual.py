import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from tensorflow.keras.applications.resnet50 import preprocess_input
from src.segmentation.segmentation import load_segmentation_model, segment_image
from src.segmentation.feature_extraction import load_feature_extractor
from src.segmentation.evaluation import load_embedding_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent

WEIGHTS_DIR = PROJECT_ROOT / "models" / "bird_fewshot_segmentation" / "weights"

SEGMENTATION_MODEL_PATH = WEIGHTS_DIR / "partB_segmenter.keras"
EMBEDDING_MODEL_PATH = WEIGHTS_DIR / "predicted_segmented_protonet_embedding.keras"

THRESHOLD_PATH = PROJECT_ROOT / "models" / "bird_fewshot_segmentation" / "threshold.txt"

TEST_IMAGES_DIR = PROJECT_ROOT / "outputs" / "segmentation" / "test_images"

def load_threshold():
    if not THRESHOLD_PATH.is_file():
        raise FileNotFoundError(
            f"Threshold file not found: {THRESHOLD_PATH}"
        )

    return float(THRESHOLD_PATH.read_text().strip())


def extract_image_embedding(
    image_path,
    segmentation_model,
    feature_extractor,
    embedding_model
):
    """Segment an image and extract its 256-dimensional embedding."""

    _, _, segmented = segment_image(
        str(image_path),
        segmentation_model
    )

    rgb = cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224))

    batch = np.expand_dims(resized.astype(np.float32), axis=0)
    batch = preprocess_input(batch)

    features = feature_extractor.predict(batch, verbose=0)
    embedding = embedding_model.predict(features, verbose=0)

    return embedding[0]


def cosine_similarity(embedding1, embedding2):
    """Calculate cosine similarity between two embeddings."""

    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return float(np.dot(embedding1, embedding2) / (norm1 * norm2))


def compare_candidates(anchor_path, candidate_paths, threshold=None):
    """Compare an anchor image against candidate images."""

    anchor_path = Path(anchor_path)
    candidate_paths = [Path(path) for path in candidate_paths]

    if not anchor_path.is_file():
        raise FileNotFoundError(f"Anchor image not found: {anchor_path}")

    if not candidate_paths:
        raise ValueError("At least one candidate image is required.")

    for path in candidate_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Candidate image not found: {path}")

    print("Loading models...")

    segmentation_model = load_segmentation_model(
        str(SEGMENTATION_MODEL_PATH)
    )

    feature_extractor = load_feature_extractor()

    embedding_model = load_embedding_model(
        str(EMBEDDING_MODEL_PATH)
    )

    print("Models loaded successfully.")

    print("\nProcessing anchor image...")

    anchor_embedding = extract_image_embedding(
        anchor_path,
        segmentation_model,
        feature_extractor,
        embedding_model
    )

    results = []

    print("\nComparing candidate images...")

    for candidate_path in candidate_paths:

        candidate_embedding = extract_image_embedding(
            candidate_path,
            segmentation_model,
            feature_extractor,
            embedding_model
        )

        similarity = cosine_similarity(
            anchor_embedding,
            candidate_embedding
        )

        results.append({
            "image": str(candidate_path),
            "similarity": similarity
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    print("\n===== Similarity Results =====")

    for index, result in enumerate(results, start=1):

        print(f"\nRank: {index}")
        print(f"Image: {result['image']}")
        print(f"Cosine Similarity: {result['similarity']:.4f}")

        if threshold is not None:
            status = (
                "Potential Match"
                if result["similarity"] >= threshold
                else "No Match"
            )
            print(f"Result: {status}")

    return results


if __name__ == "__main__":

    anchor_image = TEST_IMAGES_DIR / "anchor.jpg"

    candidate_images = [
        TEST_IMAGES_DIR / "candidate1.jpg",
        TEST_IMAGES_DIR / "candidate2.jpg",
        TEST_IMAGES_DIR / "candidate3.jpg"
    ]

    threshold = load_threshold()

    print(f"Using Threshold: {threshold:.4f}")

    compare_candidates(
        anchor_image,
        candidate_images,
        threshold=threshold
    )