"""Train Part B: 4-class segmentation (background / bird / cat / dog).

Run from the project root:
    python -m src.segmentation.train
"""
import json
import os
import sys
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow.keras import callbacks, optimizers  # noqa: E402

from src.utils.config import PROJECT_ROOT, load_config  # noqa: E402
from src.segmentation.dataset import CLASS_NAMES, NUM_CLASSES, load_segmentation_dataset  # noqa: E402
from src.segmentation.metrics import add_confusion, new_confusion, summarize  # noqa: E402
from src.segmentation.model import SparseCEDiceLoss, build_unet  # noqa: E402
from src.segmentation.postprocess import overlay  # noqa: E402


def _prepare(image, mask):
    return tf.cast(image, tf.float32), tf.cast(mask, tf.int32)


def _augment(image, mask):
    """Horizontal flip applied identically to image and mask."""
    flip = tf.random.uniform(()) < 0.5
    mask = mask[..., tf.newaxis]
    image = tf.cond(flip, lambda: tf.image.flip_left_right(image), lambda: image)
    mask = tf.cond(flip, lambda: tf.image.flip_left_right(mask), lambda: mask)
    return image, tf.squeeze(mask, axis=-1)


def make_dataset(X, Y, batch_size, training, seed):
    """Generator-based pipeline: avoids embedding the whole array in the TF graph."""
    size = X.shape[1]

    def gen():
        for i in range(len(X)):
            yield X[i], Y[i]

    ds = tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            tf.TensorSpec((size, size, 3), tf.uint8),
            tf.TensorSpec((size, size), tf.uint8),
        ),
    )
    if training:
        ds = ds.shuffle(min(len(X), 1000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(_prepare, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def save_visual_samples(X, Y, pred, paths, out_path, n=6):
    """Image | ground truth | prediction, for the report."""
    idx = np.random.RandomState(0).choice(len(X), min(n, len(X)), replace=False)
    fig, axes = plt.subplots(len(idx), 3, figsize=(9, 3 * len(idx)))
    axes = np.atleast_2d(axes)
    for row, i in enumerate(idx):
        img_bgr = cv2.cvtColor(X[i], cv2.COLOR_RGB2BGR)
        gt = cv2.cvtColor(overlay(img_bgr, Y[i]), cv2.COLOR_BGR2RGB)
        pr = cv2.cvtColor(overlay(img_bgr, pred[i]), cv2.COLOR_BGR2RGB)
        name = os.path.basename(paths[i])
        for col, (panel, title) in enumerate([(X[i], "image"), (gt, "ground truth"), (pr, "prediction")]):
            axes[row, col].imshow(panel)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(title)
        axes[row, 0].text(0, -6, name, fontsize=8, va="bottom")
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close()


def save_training_plots(hist, metrics, out_path):
    fig, ax = plt.subplots(1, 3, figsize=(18, 4))
    ax[0].plot(hist.history["loss"], label="train")
    ax[0].plot(hist.history["val_loss"], label="validation")
    ax[0].set_title("Loss (CE + Dice)")
    ax[0].legend()

    ax[1].plot(hist.history["sparse_categorical_accuracy"], label="train")
    ax[1].plot(hist.history["val_sparse_categorical_accuracy"], label="validation")
    ax[1].set_title("Pixel accuracy (training)")
    ax[1].legend()

    names = list(metrics["per_class"].keys())
    ious = [metrics["per_class"][n]["iou"] or 0.0 for n in names]
    dices = [metrics["per_class"][n]["dice"] or 0.0 for n in names]
    x = np.arange(len(names))
    ax[2].bar(x - 0.2, ious, width=0.4, label="IoU")
    ax[2].bar(x + 0.2, dices, width=0.4, label="Dice")
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(names)
    ax[2].set_ylim(0, 1)
    ax[2].set_title("Validation IoU / Dice per class")
    ax[2].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def main(config_path=None):
    cfg = load_config(config_path)
    scfg = cfg["segmentation"]
    seed = cfg["seed"]
    size = scfg["img_size"]
    bs = scfg["batch_size"]

    out_model = os.path.join(cfg["models_dir"], scfg["model_file"])
    out_dir = os.path.dirname(out_model)
    os.makedirs(out_dir, exist_ok=True)

    report_dir = os.path.join(PROJECT_ROOT, scfg["output_dir"], "val_predicted_masks")
    os.makedirs(report_dir, exist_ok=True)

    tf.keras.utils.set_random_seed(seed)

    # Data
    data = load_segmentation_dataset(cfg)
    Xtr, Ytr = data["X_train"], data["y_train"]
    Xva, Yva = data["X_val"], data["y_val"]

    train_ds = make_dataset(Xtr, Ytr, bs, training=True, seed=seed)
    val_ds = make_dataset(Xva, Yva, bs, training=False, seed=seed)

    # Model
    model = build_unet(size, NUM_CLASSES, scfg["base_filters"])
    model.compile(
        optimizer=optimizers.Adam(scfg["learning_rate"]),
        loss=SparseCEDiceLoss(num_classes=NUM_CLASSES),
        metrics=["sparse_categorical_accuracy"],
    )
    model.summary()

    # Training
    print("\nStarting training...")
    t0 = time.time()
    hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=scfg["epochs"],
        callbacks=[
            callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5),
        ],
    )
    train_time = time.time() - t0

    # Validation metrics (batch by batch so the full probability maps never sit in memory)
    print("\nEvaluating on validation set...")
    cm = new_confusion(NUM_CLASSES)
    pred_all = np.zeros_like(Yva)
    t0 = time.time()
    for start in range(0, len(Xva), bs):
        batch = Xva[start:start + bs]
        probs = model.predict(batch.astype(np.float32), verbose=0)
        pred = probs.argmax(axis=-1).astype(np.uint8)
        pred_all[start:start + len(batch)] = pred
        add_confusion(cm, Yva[start:start + len(batch)], pred)
    val_inference_time = time.time() - t0

    metrics = summarize(cm, CLASS_NAMES)
    print(
        f"\nValidation pixel accuracy: {metrics['pixel_accuracy']:.4f} | "
        f"mean IoU: {metrics['mean_iou']:.4f} | mean Dice: {metrics['mean_dice']:.4f} | "
        f"animal mean IoU: {metrics['foreground_mean_iou']:.4f}"
    )
    for name, m in metrics["per_class"].items():
        print(f"  {name:<11} IoU={m['iou']:.4f}  Dice={m['dice']:.4f}  pixels={m['true_pixels']}")

    # Save predicted validation masks (label PNGs: 0 bg, 1 bird, 2 cat, 3 dog)
    for i, path in enumerate(data["val_paths"]):
        stem = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(report_dir, stem + ".png"), pred_all[i])

    # Report artefacts
    save_training_plots(hist, metrics, os.path.join(out_dir, "partB_metrics.png"))
    save_visual_samples(Xva, Yva, pred_all, data["val_paths"],
                        os.path.join(out_dir, "partB_val_predictions.png"))

    model.save(out_model)

    results = {
        "task": "Part B multi-class segmentation",
        "classes": CLASS_NAMES,
        "img_size": size,
        "split": {
            "train_samples": int(len(Xtr)),
            "val_samples": int(len(Xva)),
            "val_fraction": scfg["val_split"],
        },
        "epochs_run": len(hist.history["loss"]),
        "best_val_loss": float(min(hist.history["val_loss"])),
        "train_time_s": train_time,
        "val_inference_time_s": val_inference_time,
        "val_inference_time_per_image_s": val_inference_time / max(len(Xva), 1),
        "validation": metrics,
    }
    with open(os.path.join(out_dir, "partB_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\nTraining completed.")
    print("Model saved to:", out_model)
    print("Validation predicted masks:", report_dir)
    print("Results saved to:", out_dir)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
