"""Shared helpers (used by Part A, Part E and the other teams)."""
import os
import glob
import cv2
import numpy as np

EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def find_mask(img_path):
    """Mask has the same relative path as the image but inside 'masks'."""
    mask_base = img_path.replace(os.sep + "images" + os.sep, os.sep + "masks" + os.sep)
    stem = os.path.splitext(mask_base)[0]
    for ext in EXTS:
        if os.path.exists(stem + ext):
            return stem + ext
    return None


def list_images(dataset_dir, animal, require_mask=False):
    """Return list of (image_path, subclass_name) for Bird / Cat / Dog."""
    root = os.path.join(dataset_dir, animal, "images")
    items = []
    for sub in sorted(os.listdir(root)):
        sub_dir = os.path.join(root, sub)
        if not os.path.isdir(sub_dir):
            continue
        for f in sorted(glob.glob(os.path.join(sub_dir, "*"))):
            if f.lower().endswith(EXTS):
                if require_mask and find_mask(f) is None:
                    continue
                items.append((f, sub))
    return items


def apply_mask(img_rgb, mask):
    """Keep foreground pixels, zero the rest (black background). mask > 0 = foreground."""
    fg = (mask > 0).astype(np.uint8)
    return img_rgb * fg[..., None]


def load_image(path, img_size, mask_path=None):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    if mask_path is not None:
        m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        img = apply_mask(img, m)
    return cv2.resize(img, (img_size, img_size))