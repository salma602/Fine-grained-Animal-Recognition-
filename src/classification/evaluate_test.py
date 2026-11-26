
"""Evaluate Part A on the untouched test set.

Run from the project root:
py -m src.classification.evaluate_test
"""

import os
import json
import time

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

from tensorflow.keras.models import load_model

from src.utils.config import load_config
from src.classification.dataset import load_parent_dataset


def main(config_path=None):

    # Load configuration
    cfg = load_config(config_path)
    ccfg = cfg["classification"]

    classes = ccfg["classes"]

    out_model = os.path.join(
        cfg["models_dir"],
        ccfg["model_file"]
    )

    out_dir = os.path.dirname(out_model)
    os.makedirs(out_dir, exist_ok=True)

    # Reproduce the original train/validation/test split
    print("\nLoading dataset and reproducing the original split...")

    _, _, Xtest, _, _, ytest = load_parent_dataset(cfg)

    print(f"\nTest samples: {len(Xtest)}")

    # Check that the trained model exists
    if not os.path.exists(out_model):
        raise FileNotFoundError(
            f"Trained model not found: {out_model}"
        )

    # Load the already trained model
    print("\nLoading saved model...")

    model = load_model(out_model)

    print("Model loaded successfully.")

    # Evaluate test loss and accuracy
    print("\nEvaluating on test set...")

    t0 = time.time()

    test_loss, test_accuracy = model.evaluate(
        Xtest,
        ytest,
        verbose=1
    )

    evaluation_time = time.time() - t0

    # Generate predictions
    print("\nGenerating predictions...")

    t0 = time.time()

    probs = model.predict(Xtest, verbose=1)

    inference_time = time.time() - t0

    avg_inference_time = inference_time / len(Xtest)

    pred = probs.argmax(axis=1)

    # Classification report
    report = classification_report(
        ytest,
        pred,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    print("\nTest Classification Report:")

    print(
        classification_report(
            ytest,
            pred,
            target_names=classes,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        ytest,
        pred
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.imshow(cm, cmap="Blues")

    ax.set_title("Part A - Test Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes)

    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)

    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    plt.tight_layout()

    confusion_matrix_path = os.path.join(
        out_dir,
        "partA_test_confusion_matrix.png"
    )

    plt.savefig(
        confusion_matrix_path,
        dpi=120,
        bbox_inches="tight"
    )

    plt.close()

    # Save test results
    results = {
        "test_samples": int(len(Xtest)),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "evaluation_time_s": float(evaluation_time),
        "inference_time_s": float(inference_time),
        "avg_inference_time_per_image_s": float(avg_inference_time),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "classes": classes
    }

    results_path = os.path.join(
        out_dir,
        "partA_test_results.json"
    )

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print final results
    print("\nTest Evaluation Completed Successfully!")

    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Evaluation Time: {evaluation_time:.2f} seconds")
    print(f"Inference Time: {inference_time:.2f} seconds")
    print(
        f"Average Inference Time per Image: "
        f"{avg_inference_time:.6f} seconds"
    )

    print("\nResults saved to:", results_path)
    print("Confusion Matrix saved to:", confusion_matrix_path)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
