
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "detection"

DETECTOR_PATH = MODEL_DIR / "best_bird_detector.pt"
EMBEDDER_PATH = MODEL_DIR / "detected_cropped_protonet_embedding.keras"
RESNET_PATH = MODEL_DIR / "resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5"
THRESHOLD_PATH = MODEL_DIR / "match_threshold.json"


class IndividualBirdMatcher:

    def __init__(self):
        self.detector = None
        self.resnet = None
        self.embedder = None
        self.threshold = None
        self.ratio = None

    def load(self):

        required = [
            DETECTOR_PATH,
            EMBEDDER_PATH,
            RESNET_PATH,
            THRESHOLD_PATH
        ]

        for path in required:
            if not path.exists():
                raise FileNotFoundError(f"Missing model file: {path}")

        # Load YOLO detector
        self.detector = YOLO(str(DETECTOR_PATH))

        # Load ResNet50 feature extractor
        self.resnet = ResNet50(
            weights=None,
            include_top=False,
            pooling="avg",
            input_shape=(224, 224, 3)
        )

        self.resnet.load_weights(str(RESNET_PATH))

        # IMPORTANT:
        # The supplied .keras file is loaded as weights,
        # using the architecture from the supplied script.
        self.embedder = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(2048,)),
            tf.keras.layers.Dense(512, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(256)
        ])

        self.embedder.load_weights(str(EMBEDDER_PATH))

        with open(THRESHOLD_PATH, "r") as f:
            config = json.load(f)

        self.threshold = float(config["threshold"])
        self.ratio = float(config.get("ratio", 1.0))

        return self

    def crop_bird(self, image):

        result = self.detector.predict(
            source=image,
            conf=0.25,
            verbose=False
        )[0]

        h, w = image.shape[:2]

        if result.boxes is not None and len(result.boxes) > 0:

            i = int(result.boxes.conf.argmax())

            x1, y1, x2, y2 = map(
                int, result.boxes.xyxy[i].tolist()
            )

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            if x2 > x1 and y2 > y1:
                return image[y1:y2, x1:x2].copy()

        return image.copy()

    def get_embedding(self, image):

        crop = self.crop_bird(image)

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        resized = tf.image.resize(
            rgb,
            (224, 224)
        )

        processed = preprocess_input(resized)

        features = self.resnet(
            tf.expand_dims(processed, 0),
            training=False
        )

        embedding = self.embedder(
            features,
            training=False
        ).numpy()[0]

        return embedding, crop

    def compare(self, anchor, candidates):

        anchor_name, anchor_image = anchor

        anchor_embedding, anchor_crop = self.get_embedding(
            anchor_image
        )

        results = []

        for name, image in candidates:

            embedding, crop = self.get_embedding(image)

            distance = float(
                np.sum((anchor_embedding - embedding) ** 2)
            )

            results.append({
                "name": name,
                "distance": distance,
                "crop": crop
            })

        results.sort(key=lambda x: x["distance"])

        best_name = None

        if results:

            best_distance = results[0]["distance"]

            if best_distance <= self.threshold:

                if len(results) > 1 and results[1]["distance"] > 0:

                    ratio_value = (
                        best_distance / results[1]["distance"]
                    )

                    if ratio_value <= self.ratio:
                        best_name = results[0]["name"]

                else:
                    best_name = results[0]["name"]

        for item in results:
            item["within_threshold"] = (
                item["distance"] <= self.threshold
            )
            item["is_match"] = (
                item["name"] == best_name
            )

        return {
            "anchor": {
                "name": anchor_name,
                "crop": anchor_crop
            },
            "results": results,
            "best_match": best_name,
            "threshold": self.threshold,
            "ratio": self.ratio
        }
