"""Bird species recognition from the segmented bird (Part D b). No GUI code.

        segment (bird class only) -> from-scratch CNN embedding -> nearest species prototype

Uses the same U-Net segmenter and embedding model as the individual test
(the from-scratch CNN, no pretrained weights). The species prototypes come from
models/bird_fewshot_scratch/prototypes.npz; if that file does not exist it is
built once from the labelled images in bird_recognition.support_dir (config.yaml).

    recognizer = BirdSegmentationRecognizer().load()
    out = recognizer.recognize(image_bgr)
    out["subclass"], out["similarity"], out["mask"], out["segmented"]
"""
import os

from src.recognition.bird_matching import EMBEDDING_MODEL_PATH, segmenter_model_path
from src.recognition.fewshot_recognizer import BirdFewShotRecognizer
from src.utils.config import PROJECT_ROOT, load_config
from src.segmentation.segmentation import (create_segmented_bird, load_segmentation_model, predict_mask,)

def prototypes_path(cfg=None):
    cfg = cfg or load_config()
    return os.path.join(cfg["models_dir"], cfg["bird_recognition"]["segmentation"]["prototypes"])


def support_dir(cfg=None):
    cfg = cfg or load_config()
    path = cfg["bird_recognition"]["support_dir"]
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def missing_files(cfg=None):
    """Human-readable list of what is missing (empty = ready to run)."""
    cfg = cfg or load_config()
    missing = [str(p) for p in (segmenter_model_path(), EMBEDDING_MODEL_PATH) if not os.path.isfile(p)]
    if not os.path.isfile(prototypes_path(cfg)) and not os.path.isdir(support_dir(cfg)):
        missing.append(f"{prototypes_path(cfg)} (or the labelled bird images in {support_dir(cfg)} to build it)")
    return missing


def detection_files(cfg=None):
    """(detector, embedding model, prototypes) used by the detection branch."""
    cfg = cfg or load_config()
    models_dir = cfg.get("models_dir", "models")
    branch = cfg["bird_recognition"]["detection"]
    detector = cfg.get("detection", {}).get("model_file", "detection/best_bird_detector.pt")
    return tuple(os.path.join(models_dir, name)
                 for name in (detector, branch["embedding_model"], branch["prototypes"]))


def missing_detection_files(cfg=None):
    cfg = cfg or load_config()
    detector, embedder, prototypes = detection_files(cfg)
    missing = [p for p in (detector, embedder) if not os.path.isfile(p)]
    if not os.path.isfile(prototypes) and not os.path.isdir(support_dir(cfg)):
        missing.append(f"{prototypes} (or the labelled bird images in {support_dir(cfg)} to build it)")
    return missing


def load_detection_recognizer(crop, cfg=None):
    """crop(image_bgr) -> detected bird crop (used only to build the prototypes)."""
    cfg = cfg or load_config()
    _, embedder, prototypes = detection_files(cfg)
    return BirdFewShotRecognizer.from_files(
        embedder,
        prototypes,
        support_dir=support_dir(cfg),
        prepare=crop,
        k_shot=cfg["bird_recognition"].get("k_shot", 5),
    )


class BirdSegmentationRecognizer:
    def __init__(self):
        self.segmenter = None
        self.recognizer = None

    def load(self, cfg=None):
        cfg = cfg or load_config()
        missing = missing_files(cfg)
        if missing:
            raise FileNotFoundError("Missing: " + "; ".join(missing))

        self.segmenter = load_segmentation_model(str(segmenter_model_path()))

        def prepare(image_bgr):  # used only to build the prototypes
            return create_segmented_bird(image_bgr, predict_mask(image_bgr, self.segmenter))

        self.recognizer = BirdFewShotRecognizer.from_files(
            str(EMBEDDING_MODEL_PATH),
            prototypes_path(cfg),
            support_dir=support_dir(cfg),
            prepare=prepare,
            k_shot=cfg["bird_recognition"].get("k_shot", 5),
        )
        return self

    def recognize(self, image_bgr):
        from src.segmentation.segmentation import create_segmented_bird, predict_mask

        mask = predict_mask(image_bgr, self.segmenter)
        segmented = create_segmented_bird(image_bgr, mask)
        out = self.recognizer.predict(segmented)  # species (subclass) + similarity
        return {**out, "mask": mask, "segmented": segmented}