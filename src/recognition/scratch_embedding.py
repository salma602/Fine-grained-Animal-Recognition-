"""From-scratch bird embedding (no pretrained weights anywhere).

    segmented bird (BGR) -> RGB -> 128x128 (INTER_AREA) -> CNN -> 256-d embedding

The CNN was trained from random initialisation (notebooks/team2/bird_fewshot/03_train_scratch_cnn.ipynb).
It expects pixel values 0-255: the division by 255 is the first layer of the model itself, so
nothing like preprocess_input is applied here. The resize must stay identical to the one used to
prepare the training images (notebooks/team2/bird_fewshot/01_*.ipynb and 02_*.ipynb).

TensorFlow is imported only when the model is loaded.
"""
from pathlib import Path

import cv2
import numpy as np

from src.utils.config import PROJECT_ROOT

SCRATCH_DIR = Path(PROJECT_ROOT) / "models" / "bird_fewshot_scratch"
SCRATCH_MODEL_PATH = SCRATCH_DIR / "weights" / "scratch_cnn_gt_best.keras"
INPUT_SIZE = 128


def load_scratch_model(path=None):
    """Load the from-scratch embedding CNN (no custom objects needed)."""
    import tensorflow as tf

    path = Path(path) if path else SCRATCH_MODEL_PATH
    if not path.is_file():
        raise FileNotFoundError(f"From-scratch embedding model not found: {path}")
    return tf.keras.models.load_model(path, compile=False)


def prepare_input(segmented_bgr):
    """Segmented BGR image of any size -> float32 RGB array (128, 128, 3), values 0-255."""
    rgb = cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2RGB)
    small = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32)


def embed_segmented(model, segmented_bgr):
    """Segmented BGR image -> 256-d embedding (numpy vector)."""
    batch = prepare_input(segmented_bgr)[None]
    return model(batch, training=False).numpy()[0]