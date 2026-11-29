"""Trained-model locations shared by the pipeline, the scripts and the GUI. No TensorFlow import."""
import os

from src.utils.config import load_config


def segmenter_path(cfg=None):
    """Path of the trained segmenter (segmentation.model_file in config.yaml, e.g. U-Net_segmenter.keras).

    Single source of truth for every consumer (pipeline, scripts, GUI). If the
    file is not at the configured place, a copy in
    models/bird_fewshot_segmentation/weights/ (where the few-shot branch keeps
    its weights) is used. If neither exists, the configured path is returned
    so the "model not found" error names the expected location.
    """
    cfg = cfg or load_config()
    configured = os.path.join(cfg["models_dir"], cfg["segmentation"]["model_file"])
    fallback = os.path.join(
        cfg["models_dir"], "bird_fewshot_segmentation", "weights",
        os.path.basename(configured),
    )
    if not os.path.exists(configured) and os.path.exists(fallback):
        return fallback
    return configured
