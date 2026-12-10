"""Trained-model locations shared by the pipeline, the scripts and the GUI. No TensorFlow import.

Several segmenters can be available at the same time (see segmentation.alternative_models
in config.yaml). Exactly one of them is "active"; every consumer asks segmenter_path()
for the active model, so switching it switches the whole project:

    set_active_segmenter("unet_resnet50")     # what the GUI picker does for the current session
    SEGMENTER_MODEL=unet_resnet50 python scripts/integrated_test.py ...     # same, from the command line
"""
import os
import threading

from src.utils.config import load_config

DEFAULT_KEY = "unet"   # the model configured by segmentation.model_file

# Streamlit runs every browser session in its own thread, so a thread-local keeps one
# user's choice from changing the model another user is running.
_state = threading.local()


def segmenter_options(cfg=None):
    """{key: {"label", "model_file", "output_dir"}} for every selectable segmenter (default first)."""
    cfg = cfg or load_config()
    scfg = cfg["segmentation"]
    options = {
        DEFAULT_KEY: {
            "label": scfg.get("model_label", "U-Net"),
            "model_file": scfg["model_file"],
            "output_dir": scfg.get("output_dir", "outputs/segmentation"),
        }
    }
    for key, extra in (scfg.get("alternative_models") or {}).items():
        options[key] = {
            "label": extra.get("label", key),
            "model_file": extra["model_file"],
            "output_dir": extra.get("output_dir", f"outputs/segmentation_{key}"),
        }
    return options


def default_segmenter_key(cfg=None):
    cfg = cfg or load_config()
    key = cfg["segmentation"].get("default_model", DEFAULT_KEY)
    return key if key in segmenter_options(cfg) else DEFAULT_KEY


def set_active_segmenter(key):
    """Choose the segmenter for the current thread. None goes back to the default."""
    _state.key = key


def active_segmenter_key(cfg=None):
    """Active key: set_active_segmenter() > SEGMENTER_MODEL environment variable > config default.

    An unknown key is ignored (the default is used) so a stale choice can never break the app.
    """
    cfg = cfg or load_config()
    options = segmenter_options(cfg)
    for key in (getattr(_state, "key", None), os.environ.get("SEGMENTER_MODEL")):
        if key in options:
            return key
    return default_segmenter_key(cfg)


def segmenter_label(cfg=None, key=None):
    cfg = cfg or load_config()
    return segmenter_options(cfg)[key or active_segmenter_key(cfg)]["label"]


def segmenter_output_dir(cfg=None, key=None):
    """Folder (relative to the project root) with this model's metrics, plots and validation masks."""
    cfg = cfg or load_config()
    return segmenter_options(cfg)[key or active_segmenter_key(cfg)]["output_dir"]


def segmenter_path(cfg=None, key=None):
    """Path of the trained segmenter. Without `key` this is the active one.

    Single source of truth for every consumer (pipeline, scripts, GUI). If the
    file is not at the configured place, a copy in
    models/bird_fewshot_segmentation/weights/ (where the few-shot branch keeps
    its weights) is used. If neither exists, the configured path is returned
    so the "model not found" error names the expected location.
    """
    cfg = cfg or load_config()
    options = segmenter_options(cfg)
    if key is not None and key not in options:
        raise ValueError(f"Unknown segmenter '{key}'. Available: {', '.join(options)}")
    chosen = options[key or active_segmenter_key(cfg)]
    configured = os.path.join(cfg["models_dir"], chosen["model_file"])
    fallback = os.path.join(
        cfg["models_dir"], "bird_fewshot_segmentation", "weights",
        os.path.basename(configured),
    )
    if not os.path.exists(configured) and os.path.exists(fallback):
        return fallback
    return configured
