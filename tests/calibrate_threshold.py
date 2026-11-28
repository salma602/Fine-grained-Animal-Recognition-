
import sys
import random
from pathlib import Path

import numpy as np

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

FEWSHOT_DIR = PROJECT_ROOT / "models" / "bird_fewshot_segmentation"
DATA_DIR = PROJECT_ROOT / "Data" / "Birds" / "images"

from src.segmentation.segmentation import load_segmentation_model
from src.segmentation.feature_extraction import load_feature_extractor
from src.segmentation.evaluation import load_embedding_model

from test_individual import extract_image_embedding, cosine_similarity


# Reproduce the original unseen-class split
def get_unseen_classes():
    classes = sorted([
        folder.name
        for folder in DATA_DIR.iterdir()
        if folder.is_dir()
    ])

    random.seed(42)
    random.shuffle(classes)

    split_index = int(0.8 * len(classes))
    unseen_classes = sorted(classes[split_index:])

    random.seed(123)
    random.shuffle(unseen_classes)

    validation_classes = sorted(unseen_classes[:19])
    test_classes = sorted(unseen_classes[19:])

    return validation_classes, test_classes


def get_image_paths(class_name):
    class_dir = DATA_DIR / class_name

    return sorted([
        path for path in class_dir.iterdir()
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])


def extract_embeddings(classes, segmentation_model,
                        feature_extractor, embedding_model):

    embeddings = {}
    random.seed(123)

    for class_name in classes:
        image_paths = get_image_paths(class_name)

        # Limit images per class to keep processing manageable
        selected_paths = random.sample(
            image_paths,
            min(20, len(image_paths))
        )

        embeddings[class_name] = []

        print(f"Processing {class_name}: {len(selected_paths)} images")

        for image_path in selected_paths:
            embedding = extract_image_embedding(
                image_path,
                segmentation_model,
                feature_extractor,
                embedding_model
            )

            embeddings[class_name].append(embedding)

        embeddings[class_name] = np.array(
            embeddings[class_name]
        )

    return embeddings


def create_pairs(embeddings):
    positive_scores = []
    negative_scores = []

    classes = list(embeddings.keys())
    rng = random.Random(123)

    # Positive pairs: images from the same class
    for class_name in classes:
        vectors = embeddings[class_name]

        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                positive_scores.append(
                    cosine_similarity(vectors[i], vectors[j])
                )

    # Negative pairs: images from different classes
    for _ in range(len(positive_scores)):
        class_a, class_b = rng.sample(classes, 2)

        image_a = rng.choice(embeddings[class_a])
        image_b = rng.choice(embeddings[class_b])

        negative_scores.append(
            cosine_similarity(image_a, image_b)
        )

    return np.array(positive_scores), np.array(negative_scores)


def find_best_threshold(positive_scores, negative_scores):
    all_scores = np.concatenate([
        positive_scores,
        negative_scores
    ])

    thresholds = np.linspace(-1, 1, 401)

    best_threshold = None
    best_accuracy = -1

    for threshold in thresholds:
        positive_correct = np.mean(
            positive_scores >= threshold
        )

        negative_correct = np.mean(
            negative_scores < threshold
        )

        accuracy = (
            positive_correct + negative_correct
        ) / 2

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold

    return best_threshold, best_accuracy


if __name__ == "__main__":

    validation_classes, test_classes = get_unseen_classes()

    print("Validation classes:", len(validation_classes))
    print("Test classes:", len(test_classes))

    print("\nLoading models...")

    segmentation_model = load_segmentation_model(
        str(FEWSHOT_DIR / "weights" / "partB_segmenter.keras")
    )

    feature_extractor = load_feature_extractor()

    embedding_model = load_embedding_model(
        str(FEWSHOT_DIR / "weights" /
            "predicted_segmented_protonet_embedding.keras")
    )

    print("\nExtracting validation embeddings...")

    embeddings = extract_embeddings(
        validation_classes,
        segmentation_model,
        feature_extractor,
        embedding_model
    )

    positive_scores, negative_scores = create_pairs(embeddings)

    threshold, accuracy = find_best_threshold(
        positive_scores,
        negative_scores
    )

    print("\n===== Threshold Calibration =====")
    print("Positive pairs:", len(positive_scores))
    print("Negative pairs:", len(negative_scores))
    print(f"Best threshold: {threshold:.4f}")
    print(f"Validation balanced accuracy: {accuracy:.4f}")

    output_path = FEWSHOT_DIR / "threshold.txt"

    output_path.write_text(
        f"{threshold:.4f}\n",
        encoding="utf-8"
    )

    print("\nThreshold saved to:", output_path)
