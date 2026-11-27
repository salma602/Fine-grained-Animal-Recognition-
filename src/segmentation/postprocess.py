"""Turn a predicted label map into the images the other teams need.

No TensorFlow here, so this file can be imported and tested on its own.

    segmentation_transform(image_bgr, mask) is the function that
    AnimalPipeline expects in its segmentation_transform argument.
"""
import cv2
import numpy as np

from src.segmentation.dataset import BACKGROUND, BIRD, CAT, DOG

ANIMAL_LABELS = (BIRD, CAT, DOG)

# BGR colours used only for visualisation
COLORS_BGR = {BIRD: (0, 215, 255), CAT: (255, 0, 255), DOG: (255, 255, 0)}


def dominant_animal_label(mask):
    """Animal label that covers the most pixels, or None if no animal is found."""
    count, label = max((int((mask == lbl).sum()), lbl) for lbl in ANIMAL_LABELS)
    return label if count > 0 else None


def keep_label(image_bgr, mask, label):
    """Keep original pixels where mask == label. Everything else becomes black."""
    if mask.shape[:2] != image_bgr.shape[:2]:
        mask = cv2.resize(
            mask,
            (image_bgr.shape[1], image_bgr.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    keep = mask == label
    out = np.zeros_like(image_bgr)
    out[keep] = image_bgr[keep]
    return out


def segment_animal(image_bgr, mask, label=None):
    """Segmented image: animal pixels keep their original colour, background is black.

    label=None uses the dominant animal in the mask (what the integrated
    pipeline does, since it does not know the class ahead of time).
    Pass label=BIRD to force bird pixels only.
    """
    if label is None:
        label = dominant_animal_label(mask)
    if label is None:
        return np.zeros_like(image_bgr)
    return keep_label(image_bgr, mask, label)


def segmentation_transform(original_image, segmentation):
    """Signature used by AnimalPipeline(segmentation_transform=...)."""
    return segment_animal(original_image, segmentation)


def colorize(mask):
    """Label map -> BGR colour image (background stays black)."""
    out = np.zeros(mask.shape + (3,), dtype=np.uint8)
    for lbl, color in COLORS_BGR.items():
        out[mask == lbl] = color
    return out


def overlay(image_bgr, mask, alpha=0.5):
    """Blend the coloured mask over the image (for reports and screenshots)."""
    blended = cv2.addWeighted(image_bgr, 1 - alpha, colorize(mask), alpha, 0)
    out = image_bgr.copy()
    sel = mask != BACKGROUND
    out[sel] = blended[sel]
    return out
