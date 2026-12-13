import json
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "bird_fewshot_detection"

DETECTOR_PATH = PROJECT_ROOT / "models" / "detection" / "best_bird_detector.pt"
EMBEDDER_PATH = MODEL_DIR / "weights" / "scratch_protonet.keras"
THRESHOLD_PATH = MODEL_DIR / "match_threshold.json"
INPUT_SIZE = 128


def build_embedder():
    from tensorflow.keras import layers, models

    def conv_block(x, filters):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        return layers.MaxPooling2D(2)(x)

    inputs = layers.Input(shape=(INPUT_SIZE, INPUT_SIZE, 3))
    x = layers.Rescaling(1.0 / 255)(inputs)
    for filters in (32, 64, 128, 256):
        x = conv_block(x, filters)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(256)(x)
    return models.Model(inputs, outputs)


def load_embedder(path=EMBEDDER_PATH):
    model = build_embedder()
    model.load_weights(str(path))
    return model


class IndividualBirdMatcher:

    def __init__(self):
        self.detector = None
        self.embedder = None
        self.threshold = None
        self.ratio = None

    def load(self):

        for path in (DETECTOR_PATH, EMBEDDER_PATH, THRESHOLD_PATH):
            if not path.exists():
                raise FileNotFoundError(f"Missing model file: {path}")

        from ultralytics import YOLO

        self.detector = YOLO(str(DETECTOR_PATH))
        self.embedder = load_embedder()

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
        resized = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        batch = resized.astype(np.float32)[None]

        embedding = self.embedder(batch, training=False).numpy()[0]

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
