
import os
import cv2
import numpy as np
from tqdm.auto import tqdm

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input


IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32


def load_feature_extractor():
    """Load pretrained ResNet50 as a feature extractor."""
    return ResNet50(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3)
    )


def extract_features(image_paths, resnet_model=None):
    """
    Extract 2048-dimensional features from segmented images.
    Uses the same preprocessing as the original experiment.
    """

    if not image_paths:
        raise ValueError("No image paths were provided.")

    if resnet_model is None:
        resnet_model = load_feature_extractor()

    all_features = []

    for start in tqdm(range(0, len(image_paths), BATCH_SIZE)):

        batch_paths = image_paths[start:start + BATCH_SIZE]
        batch_images = []

        for path in batch_paths:
            img = cv2.imread(path)

            if img is None:
                raise ValueError(f"Could not read image: {path}")

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMAGE_SIZE)

            batch_images.append(img)

        batch_images = np.array(batch_images, dtype=np.float32)
        batch_images = preprocess_input(batch_images)

        features = resnet_model.predict(
            batch_images,
            verbose=0
        )

        all_features.append(features)

    all_features = np.concatenate(all_features, axis=0)

    print("Extracted features shape:", all_features.shape)

    return all_features


def save_features(
    features,
    labels,
    paths,
    class_names,
    output_path
):
    """Save extracted features and their metadata."""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    np.savez_compressed(
        output_path,
        features=features,
        labels=labels,
        paths=paths,
        class_names=class_names
    )

    print("Features saved successfully!")
    print("Path:", output_path)
    print("Shape:", features.shape)
