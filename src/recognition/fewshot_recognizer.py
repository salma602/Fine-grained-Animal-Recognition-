"""Subclass recognition for the integrated pipeline.

BirdFewShotRecognizer: few-shot (ProtoNet) bird species recognition. A
prototype (mean embedding) is built for every species from a few labelled
support images; a new bird gets the species of the nearest prototype. The
prototypes are cached in an .npz file next to the embedding model.

CatDogClassifier: plain image classifier for cat/dog breeds (Keras model plus a
class_names.json).

Both expose predict(image_bgr, **kwargs) -> {"subclass": str, "similarity": float},
which is what AnimalPipeline expects. TensorFlow is imported lazily.
"""
import json
import os
import random

import cv2
import numpy as np

from src.recognition.bird_matching import IMAGE_EXTENSIONS, cosine_similarity
from tensorflow.keras.applications.resnet50 import preprocess_input


class UnavailableRecognizer:
    """Placeholder when a model is missing: the pipeline still runs, the output says why."""

    def __init__(self, reason):
        self.reason = reason

    def predict(self, image, **kwargs):
        return {"subclass": "unknown", "similarity": None, "error": self.reason}


def embed_for_recognition(image_bgr, feature_extractor, embedding_model):
    """BGR image -> ProtoNet embedding (ResNet50 features -> embedding network)."""

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    batch = cv2.resize(rgb, (224, 224)).astype(np.float32)[None]
    features = feature_extractor.predict(preprocess_input(batch), verbose=0)
    return embedding_model.predict(features, verbose=0)[0]


class BirdFewShotRecognizer:
    def __init__(self, prototypes):
        """prototypes: {species name: embedding vector}"""
        if not prototypes:
            raise ValueError("No prototypes: the support set is empty.")
        self.names = list(prototypes)
        self.matrix = np.stack([np.asarray(prototypes[n], dtype=np.float32) for n in self.names])
        self.embed = None  # set by from_files(); tests can set it directly

    # -- inference ---------------------------------------------------
    def predict(self, image_bgr, **kwargs):
        embedding = self.embed(image_bgr)
        distances = ((self.matrix - embedding[None, :]) ** 2).sum(axis=1)  # ProtoNet: squared euclidean
        best = int(distances.argmin())
        return {
            "subclass": self.names[best],
            "similarity": cosine_similarity(embedding, self.matrix[best]),
        }

    # -- prototypes ---------------------------------------------------
    @staticmethod
    def build_prototypes(support_dir, prepare, embed, k_shot=5, seed=42):
        """Mean embedding of up to k_shot support images per species folder.

        prepare(image_bgr) -> image fed to the model (identity for detected
        crops of a cropped support set, segmentation for the segmented branch).
        """
        rng = random.Random(seed)
        prototypes = {}
        for species in sorted(os.listdir(support_dir)):
            folder = os.path.join(support_dir, species)
            if not os.path.isdir(folder):
                continue
            files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTENSIONS))
            rng.shuffle(files)
            vectors = []
            for name in files[:k_shot]:
                image = cv2.imread(os.path.join(folder, name))
                if image is not None:
                    vectors.append(embed(prepare(image)))
            if vectors:
                prototypes[species] = np.mean(vectors, axis=0)
        return prototypes

    @staticmethod
    def save_prototypes(prototypes, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        names = list(prototypes)
        np.savez_compressed(path, names=np.array(names), vectors=np.stack([prototypes[n] for n in names]))

    @staticmethod
    def load_prototypes(path):
        data = np.load(path, allow_pickle=False)
        return dict(zip(data["names"].tolist(), data["vectors"]))

    @classmethod
    def from_files(cls, embedding_model_path, prototypes_path, feature_extractor,
                   support_dir=None, prepare=None, k_shot=5):
        """Load the embedding model and prototypes. Missing prototypes are built
        from support_dir (and cached) when a support set is available."""
        import tensorflow as tf

        if not os.path.exists(embedding_model_path):
            raise FileNotFoundError(f"Embedding model not found: {embedding_model_path}")
        model = tf.keras.models.load_model(embedding_model_path, compile=False)

        def embed(image_bgr):
            if feature_extractor is None:
                # From-scratch CNN: it takes the segmented image directly (no ResNet50 features)
                from src.recognition.scratch_embedding import embed_segmented
                return embed_segmented(model, image_bgr)
            return embed_for_recognition(image_bgr, feature_extractor, model)

        if os.path.exists(prototypes_path):
            prototypes = cls.load_prototypes(prototypes_path)
        else:
            if not support_dir or not os.path.isdir(support_dir):
                raise FileNotFoundError(
                    f"Prototypes not found: {prototypes_path}, and no support set to build them "
                    f"from (support_dir: {support_dir}). Run scripts/build_prototypes.py."
                )
            prototypes = cls.build_prototypes(support_dir, prepare or (lambda im: im), embed, k_shot)
            cls.save_prototypes(prototypes, prototypes_path)

        recognizer = cls(prototypes)
        recognizer.embed = embed
        return recognizer


class CatDogClassifier:
    def __init__(self, model, class_names, img_size=224):
        self.model = model
        self.class_names = class_names
        self.img_size = img_size

    @classmethod
    def from_files(cls, model_path, class_names_path, img_size=224):
        import tensorflow as tf

        for path in (model_path, class_names_path):
            if not os.path.exists(path):
                raise FileNotFoundError(f"Cat/dog recognition file not found: {path}")
        with open(class_names_path) as f:
            class_names = json.load(f)
        return cls(tf.keras.models.load_model(model_path, compile=False), class_names, img_size)

    def predict(self, image_bgr, **kwargs):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (self.img_size, self.img_size)).astype(np.float32)[None]
        probs = self.model.predict(x, verbose=0)[0]
        best = int(probs.argmax())
        return {"subclass": self.class_names[best], "similarity": float(probs[best])}
