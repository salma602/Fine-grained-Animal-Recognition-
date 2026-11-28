"""Pixel-level segmentation metrics (NumPy only, no TensorFlow).

IoU  = TP / (TP + FP + FN)
Dice = 2TP / (2TP + FP + FN)
Pixel accuracy = correctly labelled pixels / all pixels
"""
import numpy as np


def new_confusion(num_classes):
    return np.zeros((num_classes, num_classes), dtype=np.int64)


def add_confusion(cm, y_true, y_pred):
    """Accumulate a confusion matrix (rows = true class, cols = predicted)."""
    n = cm.shape[0]
    idx = y_true.reshape(-1).astype(np.int64) * n + y_pred.reshape(-1).astype(np.int64)
    cm += np.bincount(idx, minlength=n * n).reshape(n, n)
    return cm


def _clean(x):
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else x


def summarize(cm, class_names):
    """Turn a confusion matrix into IoU / Dice / pixel accuracy numbers."""
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    total = cm.sum()

    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (tp + fp + fn)
        dice = 2.0 * tp / (2.0 * tp + fp + fn)

    per_class = {
        name: {
            "iou": _clean(iou[i]),
            "dice": _clean(dice[i]),
            "true_pixels": int(cm[i].sum()),
        }
        for i, name in enumerate(class_names)
    }

    return {
        "pixel_accuracy": _clean(tp.sum() / total) if total else None,
        "mean_iou": _clean(np.nanmean(iou)),
        "mean_dice": _clean(np.nanmean(dice)),
        # Mean over the animal classes only (background excluded)
        "foreground_mean_iou": _clean(np.nanmean(iou[1:])),
        "foreground_mean_dice": _clean(np.nanmean(dice[1:])),
        "per_class": per_class,
    }
