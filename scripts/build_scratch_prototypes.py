"""Build the from-scratch bird prototypes and the mean embedding used for mean centring.

    python scripts/build_scratch_prototypes.py

Writes, in models/bird_fewshot_scratch/:
    prototypes.npz       one prototype (mean embedding of 5 support images) per species, all species
    embedding_mean.npz   mean of the prototypes of the TRAINING species only (fit + val classes of
                         outputs/bird_fewshot_scratch/class_split.json). The unseen test species
                         are not used for the mean.

Images are prepared exactly as at inference time:
    U-Net bird mask -> black background -> 128x128 -> from-scratch CNN.
Needs the bird dataset (Data/Birds/images or Data/Bird/images).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.recognition.bird_matching import segmenter_model_path
from src.recognition.fewshot_recognizer import BirdFewShotRecognizer
from src.recognition.scratch_embedding import SCRATCH_DIR, embed_segmented, load_scratch_model
from src.segmentation.segmentation import (
    create_segmented_bird, load_segmentation_model, predict_mask,
)

DATA_DIR = next(
    (d for d in (PROJECT_ROOT / "Data" / "Birds" / "images", PROJECT_ROOT / "Data" / "Bird" / "images")
     if d.is_dir()),
    None,
)
SPLIT_PATH = PROJECT_ROOT / "outputs" / "bird_fewshot_scratch" / "class_split.json"
PROTOTYPES_PATH = SCRATCH_DIR / "prototypes.npz"
MEAN_PATH = SCRATCH_DIR / "embedding_mean.npz"
K_SHOT = 5


def main():
    if DATA_DIR is None:
        raise SystemExit("Bird dataset not found in Data/Birds/images or Data/Bird/images")
    if not SPLIT_PATH.is_file():
        raise SystemExit(f"Class split not found: {SPLIT_PATH}")

    split = json.loads(SPLIT_PATH.read_text())
    train_species = sorted(set(split["fit"]) | set(split["val"]))
    test_species = sorted(split["test"])
    print("Training species (used for the mean):", len(train_species))
    print("Unseen test species (NOT used for the mean):", len(test_species))

    print("\nLoading models...")
    seg = load_segmentation_model(str(segmenter_model_path()))
    cnn = load_scratch_model()

    def prepare(image_bgr):
        return create_segmented_bird(image_bgr, predict_mask(image_bgr, seg))

    start = time.time()
    done = {"n": 0}

    def embed(segmented_bgr):
        done["n"] += 1
        if done["n"] % 100 == 0:
            print(f"  {done['n']} images embedded ({time.time() - start:.0f} s)")
        return embed_segmented(cnn, segmented_bgr)

    print(f"\nBuilding prototypes ({K_SHOT} support images per species)...")
    prototypes = BirdFewShotRecognizer.build_prototypes(str(DATA_DIR), prepare, embed, k_shot=K_SHOT)

    expected = set(train_species) | set(test_species)
    missing = expected - set(prototypes)
    extra = set(prototypes) - expected
    if missing or extra:
        raise SystemExit(f"Species mismatch with class_split.json | missing: {sorted(missing)[:5]} "
                         f"| extra: {sorted(extra)[:5]}")

    BirdFewShotRecognizer.save_prototypes(prototypes, str(PROTOTYPES_PATH))

    mean = np.stack([prototypes[s] for s in train_species]).mean(axis=0).astype(np.float32)
    np.savez(MEAN_PATH, mean=mean, species=np.array(train_species))

    vectors = np.stack(list(prototypes.values()))
    print(f"\nDone in {(time.time() - start) / 60:.1f} min")
    print("Prototypes:", vectors.shape, "| mean prototype norm: %.3f" % np.linalg.norm(vectors, axis=1).mean())
    print("Mean vector:", mean.shape, "| norm: %.3f" % np.linalg.norm(mean))
    print("Saved:", PROTOTYPES_PATH)
    print("Saved:", MEAN_PATH)


if __name__ == "__main__":
    main()