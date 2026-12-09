
import os
import cv2
import numpy as np
import tensorflow as tf


BIRD_CLASS = 1
IMAGE_SIZE = (256, 256)


def load_segmentation_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    from src.segmentation.loading import load_segmenter_model

    return load_segmenter_model(model_path)


def predict_mask(image_bgr, seg_model):
    """Generate a multiclass predicted segmentation mask."""

    h, w = image_bgr.shape[:2]

    rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    x = cv2.resize(
        rgb,
        IMAGE_SIZE
    ).astype(np.float32)[None]

    probs = seg_model.predict(
        x,
        verbose=0
    )[0]

    small_mask = probs.argmax(
        axis=-1
    ).astype(np.uint8)

    predicted_mask = cv2.resize(
        small_mask,
        (w, h),
        interpolation=cv2.INTER_NEAREST
    )

    return predicted_mask


def create_segmented_bird(image_bgr, predicted_mask):
    """Keep bird pixels and turn the background black."""

    segmented_image = np.zeros_like(image_bgr)

    bird_pixels = predicted_mask == BIRD_CLASS

    segmented_image[bird_pixels] = image_bgr[bird_pixels]

    return segmented_image


def segment_image(image_path, seg_model):
    """Read, segment, and return the original image, mask, and result."""

    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        raise ValueError(
            f"Could not read image: {image_path}"
        )

    predicted_mask = predict_mask(
        image_bgr,
        seg_model
    )

    segmented_image = create_segmented_bird(
        image_bgr,
        predicted_mask
    )

    return image_bgr, predicted_mask, segmented_image


def save_segmented_image(image_path, seg_model, output_dir):
    """Save the predicted mask and segmented bird image."""

    image_bgr, predicted_mask, segmented_image = segment_image(
        image_path,
        seg_model
    )

    os.makedirs(output_dir, exist_ok=True)

    filename = os.path.splitext(
        os.path.basename(image_path)
    )[0]

    cv2.imwrite(
        os.path.join(output_dir, filename + "_mask.png"),
        predicted_mask
    )

    cv2.imwrite(
        os.path.join(output_dir, filename + "_segmented.png"),
        segmented_image
    )

    return segmented_image, predicted_mask
