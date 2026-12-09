"""Evaluate a trained segmenter on the validation split and save what the GUI shows.

Use it for a model that was trained somewhere else (for example the Colab notebook), so its
Metrics and Validation tabs in the Segmentation page are filled in:

    python -m src.segmentation.evaluate_model                        # the default model
    python -m src.segmentation.evaluate_model --model unet_resnet50   # a key from config.yaml

The split is the same one train.py uses (seed and val_split from config.yaml), so the numbers
are comparable between models. Files are written to the model's output_dir (config.yaml):
partB_results.json, partB_metrics.png, partB_val_predictions.png and val_predicted_masks/.
"""
import argparse
import json
import os
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.segmentation.dataset import CLASS_NAMES, NUM_CLASSES, load_segmentation_dataset  # noqa: E402
from src.segmentation.loading import load_segmenter_model  # noqa: E402
from src.segmentation.metrics import add_confusion, new_confusion, summarize  # noqa: E402
from src.segmentation.model import SparseCEDiceLoss  # noqa: F401,E402  (registers the loss)
from src.segmentation.train import save_visual_samples  # noqa: E402
from src.utils.config import PROJECT_ROOT, load_config  # noqa: E402
from src.utils.model_paths import (  # noqa: E402
    default_segmenter_key, segmenter_label, segmenter_options, segmenter_output_dir, segmenter_path,
)


def save_metric_plot(metrics, out_path, title):
    names = list(metrics["per_class"])
    ious = [metrics["per_class"][n]["iou"] or 0.0 for n in names]
    dices = [metrics["per_class"][n]["dice"] or 0.0 for n in names]
    x = np.arange(len(names))
    plt.figure(figsize=(7, 4))
    plt.bar(x - 0.2, ious, width=0.4, label="IoU")
    plt.bar(x + 0.2, dices, width=0.4, label="Dice")
    plt.xticks(x, names)
    plt.ylim(0, 1)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def main(key=None, config_path=None, batch_size=8):
    cfg = load_config(config_path)
    options = segmenter_options(cfg)
    key = key or default_segmenter_key(cfg)
    if key not in options:
        raise SystemExit(f"Unknown model '{key}'. Available: {', '.join(options)}")

    model_file = segmenter_path(cfg, key)
    if not os.path.exists(model_file):
        raise SystemExit(f"Model file not found: {model_file}")
    out_dir = os.path.join(PROJECT_ROOT, segmenter_output_dir(cfg, key))
    masks_dir = os.path.join(out_dir, "val_predicted_masks")
    os.makedirs(masks_dir, exist_ok=True)

    print(f"Model: {segmenter_label(cfg, key)}\n  {model_file}")
    model = load_segmenter_model(model_file)

    data = load_segmentation_dataset(cfg)
    Xva, Yva = data["X_val"], data["y_val"]
    n_train = len(data["X_train"])
    del data["X_train"], data["y_train"]

    cm = new_confusion(NUM_CLASSES)
    pred_all = np.zeros_like(Yva)
    t0 = time.time()
    for start in range(0, len(Xva), batch_size):
        batch = Xva[start:start + batch_size]
        probs = model.predict(batch.astype(np.float32), verbose=0)
        pred = probs.argmax(axis=-1).astype(np.uint8)
        pred_all[start:start + len(batch)] = pred
        add_confusion(cm, Yva[start:start + len(batch)], pred)
    inference_time = time.time() - t0

    metrics = summarize(cm, CLASS_NAMES)
    print(
        f"Validation pixel accuracy: {metrics['pixel_accuracy']:.4f} | mean IoU: {metrics['mean_iou']:.4f} | "
        f"mean Dice: {metrics['mean_dice']:.4f} | animal mean IoU: {metrics['foreground_mean_iou']:.4f}"
    )

    for i, path in enumerate(data["val_paths"]):          # label PNGs: 0 bg, 1 bird, 2 cat, 3 dog
        stem = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(masks_dir, stem + ".png"), pred_all[i])

    save_metric_plot(metrics, os.path.join(out_dir, "partB_metrics.png"),
                     f"Validation IoU / Dice per class - {segmenter_label(cfg, key)}")
    save_visual_samples(Xva, Yva, pred_all, data["val_paths"], os.path.join(out_dir, "partB_val_predictions.png"))

    results = {
        "task": f"Part B multi-class segmentation ({segmenter_label(cfg, key)})",
        "classes": CLASS_NAMES,
        "img_size": cfg["segmentation"]["img_size"],
        "split": {
            "train_samples": int(n_train),
            "val_samples": int(len(Xva)),
            "val_fraction": cfg["segmentation"]["val_split"],
        },
        "val_inference_time_s": inference_time,
        "val_inference_time_per_image_s": inference_time / max(len(Xva), 1),
        "validation": metrics,
    }
    with open(os.path.join(out_dir, "partB_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("Saved to:", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=None, help="key from segmentation.alternative_models (default: the default model)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    main(args.model, args.config, args.batch_size)
