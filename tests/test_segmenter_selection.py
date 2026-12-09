"""Switching between segmentation models (src/utils/model_paths.py and AnimalSegmenter)."""
import os
import threading

import numpy as np
import pytest

from src.utils import model_paths as mp
from src.utils.config import load_config

CFG = {
    "models_dir": "/models",
    "segmentation": {
        "model_file": "segmentation/U-Net_segmenter.keras",
        "output_dir": "outputs/segmentation",
        "alternative_models": {
            "unet_resnet50": {
                "label": "U-Net + ResNet50",
                "model_file": "segmentation/UNet_ResNet50_segmenter.keras",
                "output_dir": "outputs/segmentation_resnet50",
            }
        },
    },
}


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    mp.set_active_segmenter(None)
    monkeypatch.delenv("SEGMENTER_MODEL", raising=False)
    yield
    mp.set_active_segmenter(None)


def test_without_alternatives_there_is_only_the_default_model():
    cfg = {"models_dir": "/m", "segmentation": {"model_file": "segmentation/U-Net_segmenter.keras"}}
    assert list(mp.segmenter_options(cfg)) == [mp.DEFAULT_KEY]
    assert mp.segmenter_path(cfg) == os.path.join("/m", "segmentation/U-Net_segmenter.keras")


def test_default_is_the_configured_model_and_active_choice_switches_it():
    assert mp.segmenter_path(CFG) == os.path.join("/models", "segmentation/U-Net_segmenter.keras")
    mp.set_active_segmenter("unet_resnet50")
    assert mp.segmenter_path(CFG) == os.path.join("/models", "segmentation/UNet_ResNet50_segmenter.keras")
    assert mp.segmenter_label(CFG) == "U-Net + ResNet50"
    assert mp.segmenter_output_dir(CFG) == "outputs/segmentation_resnet50"
    assert mp.segmenter_output_dir(CFG, key=mp.DEFAULT_KEY) == "outputs/segmentation"


def test_explicit_key_does_not_depend_on_the_active_choice():
    mp.set_active_segmenter("unet_resnet50")
    assert mp.segmenter_path(CFG, key="unet").endswith("U-Net_segmenter.keras")
    with pytest.raises(ValueError):
        mp.segmenter_path(CFG, key="nope")


def test_unknown_active_key_falls_back_to_default(monkeypatch):
    mp.set_active_segmenter("stale-key")
    assert mp.active_segmenter_key(CFG) == mp.DEFAULT_KEY
    monkeypatch.setenv("SEGMENTER_MODEL", "unet_resnet50")      # command-line choice
    assert mp.active_segmenter_key(CFG) == "unet_resnet50"


def test_choice_is_per_thread():
    mp.set_active_segmenter("unet_resnet50")
    seen = {}
    t = threading.Thread(target=lambda: seen.setdefault("key", mp.active_segmenter_key(CFG)))
    t.start(); t.join()
    assert seen["key"] == mp.DEFAULT_KEY            # another session is not affected
    assert mp.active_segmenter_key(CFG) == "unet_resnet50"


def test_config_lists_both_models_and_keeps_the_original_as_default():
    cfg = load_config()
    assert set(mp.segmenter_options(cfg)) >= {"unet", "unet_resnet50"}
    assert mp.default_segmenter_key(cfg) == "unet"
    assert cfg["segmentation"]["model_file"] == "segmentation/U-Net_segmenter.keras"


def test_animal_segmenter_follows_the_active_model(monkeypatch, tmp_path):
    from src.segmentation import predict

    cfg = {"models_dir": str(tmp_path), "segmentation": CFG["segmentation"]}
    loaded = []

    def fake_load(c):
        path = mp.segmenter_path(c)
        loaded.append(os.path.basename(path))
        return path

    monkeypatch.setattr(predict, "_load_model", fake_load)
    monkeypatch.setattr(predict, "predict_mask", lambda image, cfg, model: model)

    seg = predict.AnimalSegmenter(cfg)
    image = np.zeros((4, 4, 3), np.uint8)
    assert seg.predict(image).endswith("U-Net_segmenter.keras")
    seg.predict(image)
    assert loaded == ["U-Net_segmenter.keras"]                      # not reloaded while nothing changes
    mp.set_active_segmenter("unet_resnet50")
    assert seg.predict(image).endswith("UNet_ResNet50_segmenter.keras")
    assert loaded[-1] == "UNet_ResNet50_segmenter.keras"
