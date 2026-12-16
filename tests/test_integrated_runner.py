"""Integrated test logic (src/pipeline/runner.py + scripts) with mock models: no TensorFlow, no weights."""
import os

import cv2
import numpy as np

from src.pipeline.animal_pipeline import AnimalPipeline
from src.pipeline.runner import collect_images, process_image, report_lines, run_folder
from src.recognition.fewshot_recognizer import UnavailableRecognizer
from src.segmentation.postprocess import segmentation_transform
from src.utils.model_paths import segmenter_path


class Classifier:
    def __init__(self, label):
        self.label = label

    def predict(self, image):
        return {"class": self.label, "confidence": 0.9}


class Segmenter:
    def __init__(self, label):
        self.label = label

    def predict(self, image):
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[2:8, 2:8] = self.label
        return mask


class Detector:
    def predict(self, image):
        return [{"crop": image[2:8, 2:8], "box": (2, 2, 8, 8)}]


class Recognizer:
    def __init__(self, name):
        self.name = name

    def predict(self, image, **kwargs):
        return {"subclass": self.name, "similarity": 0.9}


def _pipeline(animal, label):
    return AnimalPipeline(
        classifier=Classifier(animal),
        segmenter=Segmenter(label),
        detector=Detector(),
        bird_recognizers={"detection": Recognizer("Crow_by_crop"),
                          "segmentation": Recognizer("Crow_by_mask")},
        cat_dog_recognizer=Recognizer("Persian"),
        segmentation_transform=segmentation_transform,
    )


def _write_image(path):
    cv2.imwrite(str(path), np.full((10, 10, 3), 128, np.uint8))


def test_bird_outputs(tmp_path):
    _write_image(tmp_path / "bird1.jpg")
    out = tmp_path / "out"
    lines = process_image(_pipeline("Bird", 1), tmp_path / "bird1.jpg", out)

    assert lines == ["bird", "Crow_by_crop", "Crow_by_mask"]
    assert (out / "bird1.txt").read_text().splitlines() == lines
    assert (out / "bird1_detection.png").exists()
    assert (out / "bird1_segmentation.png").exists()


def test_cat_outputs_use_segmented_image_and_have_no_detection_file(tmp_path):
    _write_image(tmp_path / "cat1.jpg")
    out = tmp_path / "out"
    lines = process_image(_pipeline("Cat", 2), tmp_path / "cat1.jpg", out)

    assert lines == ["cat", "Persian,Persian"]
    assert (out / "cat1.txt").read_text().splitlines() == lines
    assert (out / "cat1_segmentation.png").exists()
    assert not (out / "cat1_detection.png").exists()


def test_unavailable_recognizer_writes_unknown(tmp_path):
    _write_image(tmp_path / "dog1.jpg")
    pipeline = _pipeline("Dog", 3)
    pipeline.cat_dog_recognizer = UnavailableRecognizer("model missing")
    lines = process_image(pipeline, tmp_path / "dog1.jpg", tmp_path / "out")
    assert lines == ["dog", "unknown,unknown"]


def test_run_folder_continues_after_a_bad_image(tmp_path):
    inp = tmp_path / "in"
    inp.mkdir()
    _write_image(inp / "a.jpg")
    (inp / "b.jpg").write_bytes(b"not an image")
    messages = []
    results = run_folder(_pipeline("Bird", 1), inp, tmp_path / "out", log=messages.append)

    assert results[str(inp / "a.jpg")] == ["bird", "Crow_by_crop", "Crow_by_mask"]
    assert results[str(inp / "b.jpg")] is None
    assert any("FAILED" in m for m in messages)
    assert sorted(os.listdir(tmp_path / "out"))[0].startswith("a")


def test_collect_images_accepts_file_or_folder(tmp_path):
    _write_image(tmp_path / "x.png")
    (tmp_path / "notes.txt").write_text("ignore me")
    assert collect_images(tmp_path) == [str(tmp_path / "x.png")]
    assert collect_images(tmp_path / "x.png") == [str(tmp_path / "x.png")]


def test_report_lines_bird_without_detection():
    result = {"animal_classification": {"class": "Bird"},
              "fine_grained_recognition": {"detection": [], "segmentation": {"subclass": "Crow"}}}
    assert report_lines(result) == ["bird", "unknown", "Crow"]


def test_pipeline_both_mode_returns_both_recognitions():
    result = _pipeline("Bird", 1).run(np.zeros((10, 10, 3), np.uint8), bird_recognition_mode="both")
    assert result["fine_grained_recognition"]["segmentation"]["subclass"] == "Crow_by_mask"
    assert result["fine_grained_recognition"]["detection"][0]["recognition"]["subclass"] == "Crow_by_crop"


# ------------------------------------------------------------------
# Segmenter file name (U-Net_segmenter.keras)
# ------------------------------------------------------------------

def test_segmenter_path_uses_configured_name_and_falls_back_to_fewshot_weights(tmp_path):
    cfg = {"models_dir": str(tmp_path), "segmentation": {"model_file": "segmentation/U-Net_segmenter.keras"}}
    configured = tmp_path / "segmentation" / "U-Net_segmenter.keras"
    fallback = tmp_path / "bird_fewshot_segmentation" / "weights" / "U-Net_segmenter.keras"

    assert segmenter_path(cfg) == str(configured)          # nothing exists: expected location
    fallback.parent.mkdir(parents=True)
    fallback.write_bytes(b"x")
    assert segmenter_path(cfg) == str(fallback)            # only the few-shot copy exists
    configured.parent.mkdir(parents=True)
    configured.write_bytes(b"x")
    assert segmenter_path(cfg) == str(configured)          # configured one wins


def test_config_points_to_renamed_segmenter():
    from src.utils.config import load_config
    assert load_config()["segmentation"]["model_file"] == "segmentation/U-Net_segmenter.keras"
