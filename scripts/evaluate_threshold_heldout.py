"""Evaluate the calibrated Match / No Match threshold on held-out unseen species.

    python scripts/evaluate_threshold_heldout.py

scripts/calibrate_threshold.py tunes the threshold on 19 unseen species. This script measures the
same threshold on the other 20 unseen species. They were not used for training, for choosing the
best checkpoint, for the mean embedding or for the calibration.
Same image sampling and pair construction as the calibration script (it is imported, not copied).
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from calibrate_threshold import create_pairs, extract_embeddings, get_unseen_classes  # noqa: E402
from src.recognition.bird_matching import THRESHOLD_PATH, BirdMatcher  # noqa: E402

RESULTS_PATH = PROJECT_ROOT / "outputs" / "bird_fewshot_scratch" / "match_heldout_results.json"


def main():
    threshold = float(THRESHOLD_PATH.read_text().strip())
    _, held_out_classes = get_unseen_classes()
    print("Held-out species (not used for calibration):", len(held_out_classes))
    print("Threshold:", threshold)

    print("\nLoading models...")
    matcher = BirdMatcher().load()

    print("\nExtracting embeddings...")
    embeddings = extract_embeddings(held_out_classes, matcher)
    positive, negative = create_pairs(embeddings)

    tp = int((positive >= threshold).sum())
    fn = len(positive) - tp
    fp = int((negative >= threshold).sum())
    tn = len(negative) - fp

    recall = tp / (tp + fn)          # same-species pairs accepted
    specificity = tn / (tn + fp)     # different-species pairs rejected
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    balanced = (recall + specificity) / 2
    labels = np.concatenate([np.ones(len(positive)), np.zeros(len(negative))])
    auc = float(roc_auc_score(labels, np.concatenate([positive, negative])))

    results = {
        "threshold": threshold,
        "held_out_species": len(held_out_classes),
        "positive_pairs": len(positive),
        "negative_pairs": len(negative),
        "balanced_accuracy": balanced,
        "recall_same_species": recall,
        "specificity_different_species": specificity,
        "precision": precision,
        "f1": f1,
        "auc": auc,
    }

    print("\n===== Held-out evaluation =====")
    print(f"Positive pairs: {len(positive)} | Negative pairs: {len(negative)}")
    print(f"Balanced accuracy: {balanced:.4f}")
    print(f"Same-species pairs accepted (recall): {recall:.4f}")
    print(f"Different-species pairs rejected (specificity): {specificity:.4f}")
    print(f"Precision: {precision:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved:", RESULTS_PATH)


if __name__ == "__main__":
    main()