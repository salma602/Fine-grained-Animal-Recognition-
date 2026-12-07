"""Integrated test logic (no GUI): image -> animal class -> segmentation / detection -> subclass.

Used by scripts/integrated_test.py. For every input image it writes into the output folder:

    <name>.txt                line 1: bird | cat | dog
                              line 2: recognised subclass
                                      (bird: from the detected crop;
                                       cat/dog: "<from original image>,<from segmented image>")
                              line 3: bird only, recognised subclass from the segmented bird
    <name>_detection.png      bird only: detection visualisation
    <name>_segmentation.png   coloured multi-class segmentation mask (bird, cat and dog)

TensorFlow / ultralytics are imported only when the models are built.
"""
import os

import cv2

from src.pipeline.animal_pipeline import AnimalPipeline
from src.recognition.bird_matching import IMAGE_EXTENSIONS, list_image_files
from src.recognition.cat_dog_recognition import CatDogRecognizer
from src.recognition.fewshot_recognizer import BirdFewShotRecognizer, UnavailableRecognizer
from src.segmentation.postprocess import colorize, segmentation_transform
from src.utils.config import PROJECT_ROOT, load_config


# ------------------------------------------------------------------
# Building the real pipeline
# ------------------------------------------------------------------

class ParentClassifier:
    """Adapter: Part A returns 'Birds'/'Cats'/'Dogs', the pipeline expects 'Bird'/'Cat'/'Dog'."""

    def __init__(self, cfg):
        self.cfg = cfg

    def predict(self, image_bgr):
        from src.classification.predict import classify_parent

        label, probs = classify_parent(image_bgr, self.cfg, return_probs=True)
        return {"class": label.rstrip("s"), "confidence": max(probs.values())}


def _project_path(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _bird_recognizer(cfg, branch, feature_extractor, prepare):
    bcfg = cfg["bird_recognition"]
    try:
        return BirdFewShotRecognizer.from_files(
            os.path.join(cfg["models_dir"], bcfg[branch]["embedding_model"]),
            os.path.join(cfg["models_dir"], bcfg[branch]["prototypes"]),
            feature_extractor,
            support_dir=_project_path(bcfg["support_dir"]),
            prepare=prepare,
            k_shot=bcfg.get("k_shot", 5),
        )
    except (FileNotFoundError, OSError) as error:
        return UnavailableRecognizer(f"bird {branch} recognizer unavailable: {error}")


def build_pipeline(cfg=None):
    """AnimalPipeline wired to the trained models in models/ (see config.yaml)."""
    from src.detection.predict import BirdDetector
    from src.segmentation.feature_extraction import load_feature_extractor
    from src.segmentation.predict import AnimalSegmenter

    cfg = cfg or load_config()
    segmenter = AnimalSegmenter(cfg)   # models/segmentation/U-Net_segmenter.keras
    detector = BirdDetector(cfg)
    feature_extractor = load_feature_extractor()

    def segment(image):
        return segmentation_transform(image, segmenter.predict(image))

    def crop(image):
        return detector.predict(image)[0]["crop"]

    try:   # Part E: PyTorch ResNet-50 checkpoints in models/cat_dog_recognition/
        cat_dog = CatDogRecognizer.from_files(cfg["models_dir"])
    except (FileNotFoundError, OSError, ImportError) as error:
        cat_dog = UnavailableRecognizer(f"cat/dog recognizer unavailable: {error}")

    return AnimalPipeline(
        classifier=ParentClassifier(cfg),
        segmenter=segmenter,
        detector=detector,
        bird_recognizers={
            "detection": _bird_recognizer(cfg, "detection", feature_extractor, crop),
            "segmentation": _bird_recognizer(cfg, "segmentation", feature_extractor, segment),
        },
        cat_dog_recognizer=cat_dog,
        segmentation_transform=segmentation_transform,
    )


# ------------------------------------------------------------------
# Running on images and writing the outputs
# ------------------------------------------------------------------

def _subclass(recognition):
    return (recognition or {}).get("subclass") or "unknown"


def report_lines(result):
    """Text-file lines for one pipeline result (see the module docstring)."""
    animal = result["animal_classification"]["class"].lower()
    recognition = result["fine_grained_recognition"]

    if animal == "bird":
        detections = recognition["detection"]
        by_detection = _subclass(detections[0]["recognition"]) if detections else "unknown"
        return [animal, by_detection, _subclass(recognition["segmentation"])]
    if isinstance(recognition, dict) and "original" in recognition:   # cat / dog, "both"
        # line 2: "<subclass from the original image>,<subclass from the segmented image>"
        return [animal, f"{_subclass(recognition['original'])},{_subclass(recognition['segmented'])}"]
    return [animal, _subclass(recognition)]


def draw_detections(image_bgr, detections, color=(0, 255, 0), thickness=3):
    out = image_bgr.copy()
    for det in detections or []:
        if det.get("box") is not None:
            x1, y1, x2, y2 = det["box"]
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
    return out


def process_image(pipeline, image_path, output_dir, cat_dog_input="both"):
    """Run the pipeline on one image file and write its outputs. Returns the report lines."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    result = pipeline.run(
        image,
        bird_recognition_mode="both",
        cat_dog_recognition_input=cat_dog_input,
    )
    lines = report_lines(result)

    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(str(image_path)))[0]

    if lines[0] == "bird":
        cv2.imwrite(os.path.join(output_dir, stem + "_detection.png"),
                    draw_detections(image, result["detection"]))
    cv2.imwrite(os.path.join(output_dir, stem + "_segmentation.png"), colorize(result["segmentation"]))

    with open(os.path.join(output_dir, stem + ".txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return lines


def collect_images(path):
    """A single image file or every image in a folder."""
    path = str(path)
    if os.path.isdir(path):
        return [str(p) for p in list_image_files(path)]
    if os.path.isfile(path) and path.lower().endswith(IMAGE_EXTENSIONS):
        return [path]
    raise FileNotFoundError(f"Input must be an image or a folder of images: {path}")


def run_folder(pipeline, input_path, output_dir, cat_dog_input="both", log=print):
    """Process every image. A failing image is reported and does not stop the run.

    Returns {image_path: report lines, or None if it failed}.
    """
    images = collect_images(input_path)
    if not images:
        raise FileNotFoundError(f"No images found in: {input_path}")

    results = {}
    for index, path in enumerate(images, start=1):
        try:
            lines = process_image(pipeline, path, output_dir, cat_dog_input)
            results[path] = lines
            log(f"[{index}/{len(images)}] {os.path.basename(path)}: " + " | ".join(lines))
        except Exception as error:  # keep going: one bad image must not lose the rest
            results[path] = None
            log(f"[{index}/{len(images)}] {os.path.basename(path)}: FAILED - {error}")
    return results
