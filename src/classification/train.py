"""Train Part A.
Run from the project root:
python -m src.classification.train
"""

import os
import sys
import json
import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras import callbacks

from src.utils.config import load_config
from src.classification.dataset import load_parent_dataset
from src.classification.model import build_classifier, unfreeze_for_finetuning


def main(config_path=None):

    # Load configuration
    cfg = load_config(config_path)
    ccfg = cfg["classification"]

    classes = ccfg["classes"]

    out_model = os.path.join(cfg["models_dir"], ccfg["model_file"])
    out_dir = os.path.dirname(out_model)
    os.makedirs(out_dir, exist_ok=True)

    # Load dataset: 70% train, 15% validation, 15% test
    Xtr, Xva, Xtest, ytr, yva, ytest = load_parent_dataset(cfg)

    print("\nDataset loaded successfully.")
    print(f"Training samples: {len(Xtr)}")
    print(f"Validation samples: {len(Xva)}")
    print(f"Test samples: {len(Xtest)}")

    # Build model (MobileNetV2 transfer learning)
    model = build_classifier(cfg["img_size"], len(classes))
    model.summary()

    # Training
    print("\nStarting training...")

    t0 = time.time()

    # Phase 1: train the new classification head (MobileNetV2 frozen)
    hist = model.fit(
        Xtr,
        ytr,
        validation_data=(Xva, yva),
        epochs=ccfg["epochs"],
        batch_size=ccfg["batch_size"],
        callbacks=[
            callbacks.EarlyStopping(
                monitor="val_loss", mode="min", min_delta=1e-3,
                patience=2, restore_best_weights=True, verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor="val_loss", patience=3, factor=0.5, verbose=1
            )
        ]
    )
    best_ep = int(np.argmin(hist.history["val_loss"])) + 1
    print(f"Phase 1 stopped after {len(hist.history['loss'])} epochs | "
          f"best epoch = {best_ep} | best val_loss = {min(hist.history['val_loss']):.4f}")

    # Phase 2: fine-tune the last layers of MobileNetV2 with a small learning rate
    unfreeze_for_finetuning(
        model,
        ccfg.get("fine_tune_layers", 30),
        ccfg.get("fine_tune_lr", 1e-5)
    )
    hist2 = model.fit(
        Xtr,
        ytr,
        validation_data=(Xva, yva),
        epochs=ccfg.get("fine_tune_epochs", 10),
        batch_size=ccfg["batch_size"],
        callbacks=[
            callbacks.EarlyStopping(
                monitor="val_loss", mode="min", min_delta=1e-3,
                patience=4, restore_best_weights=True, verbose=1
            )
        ]
    )
    best_ep2 = int(np.argmin(hist2.history["val_loss"])) + 1
    print(f"Phase 2 stopped after {len(hist2.history['loss'])} epochs | "
          f"best epoch = {best_ep2} | best val_loss = {min(hist2.history['val_loss']):.4f}")

    # one history for the curves
    for k in hist2.history:
        hist.history[k] = hist.history.get(k, []) + hist2.history[k]

    train_time = time.time() - t0

    # Validation evaluation
    print("\nEvaluating on validation set...")

    t0 = time.time()

    probs = model.predict(Xva, verbose=0)

    validation_inference_time = time.time() - t0

    pred = probs.argmax(axis=1)

    val_acc = float((pred == yva).mean())

    print(f"\nValidation accuracy: {val_acc:.4f}")

    print(
        classification_report(
            yva,
            pred,
            target_names=classes
        )
    )

    # Curves + confusion matrix
    fig, ax = plt.subplots(1, 3, figsize=(18, 4))

    ax[0].plot(hist.history["loss"], label="train")
    ax[0].plot(hist.history["val_loss"], label="validation")
    ax[0].set_title("Loss")
    ax[0].legend()

    ax[1].plot(hist.history["accuracy"], label="train")
    ax[1].plot(hist.history["val_accuracy"], label="validation")
    ax[1].set_title("Accuracy")
    ax[1].legend()

    cm = confusion_matrix(yva, pred)

    ax[2].imshow(cm, cmap="Blues")
    ax[2].set_title("Validation Confusion Matrix")

    ax[2].set_xticks(range(len(classes)))
    ax[2].set_xticklabels(classes)

    ax[2].set_yticks(range(len(classes)))
    ax[2].set_yticklabels(classes)

    for i in range(len(classes)):
        for j in range(len(classes)):
            ax[2].text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(
        os.path.join(out_dir, "partA_metrics.png"),
        dpi=120,
        bbox_inches="tight"
    )

    plt.close()

    # Validation predictions
    idx = np.random.RandomState(0).choice(
        len(Xva),
        min(12, len(Xva)),
        replace=False
    )

    plt.figure(figsize=(14, 8))

    for k, i in enumerate(idx):

        plt.subplot(3, 4, k + 1)

        plt.imshow(Xva[i])
        plt.axis("off")

        plt.title(
            f"P: {classes[pred[i]]} ({probs[i].max():.2f})\n"
            f"GT: {classes[yva[i]]}",
            color="green" if pred[i] == yva[i] else "red"
        )

    plt.tight_layout()

    plt.savefig(
        os.path.join(out_dir, "partA_val_predictions.png"),
        dpi=120
    )

    plt.close()

    # Save trained model
    model.save(out_model)

    # Save training and validation results
    results = {
        "train_split": 0.70,
        "val_split": 0.15,
        "test_split": 0.15,
        "val_accuracy": val_acc,
        "train_time_s": train_time,
        "validation_inference_time_s": validation_inference_time,
        "classes": classes
    }

    with open(
        os.path.join(out_dir, "partA_results.json"),
        "w"
    ) as f:
        json.dump(results, f, indent=2)

    print("\nTraining completed successfully!")
    print("Model saved to:", out_model)
    print("Results saved to:", out_dir)
    print("Test set has NOT been used yet.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)