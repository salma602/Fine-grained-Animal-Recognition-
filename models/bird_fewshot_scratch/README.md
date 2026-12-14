# Bird Few-Shot Matching – segmented bird, trained from scratch

This is the **required** bird few-shot model of the segmentation branch (Part D b). It is trained
from random initialisation: **no pretrained weights** are used anywhere in this pipeline.

## Pipeline

```text
image -> U-Net bird mask -> bird pixels kept, background black
      -> 128x128 (INTER_AREA) -> from-scratch CNN -> 256-d embedding
      -> minus the mean embedding of the training species
      -> cosine similarity with the anchor -> compare with threshold.txt
      -> Potential Match / No Match
```

It checks whether a candidate bird image matches an anchor image, also for species the model has
never seen. It is not a fixed-class classifier.

## Files

| File | In git | Purpose |
|---|---|---|
| `weights/scratch_cnn_gt_best.keras` | no (`*.keras` is ignored) | the model used by the scripts and the GUI |
| `weights/scratch_cnn_gt_last.keras` | no | model after the last training episode |
| `embedding_mean.npz` | yes | mean of the prototypes of the 156 training species (mean centring) |
| `prototypes.npz` | yes | one prototype per species (195), from 5 support images each |
| `threshold.txt` | yes | calibrated threshold: **0.3450** |

Training outputs are in `outputs/bird_fewshot_scratch/` (`class_split.json`, `training_history_gt.json`,
`training_curves_gt.png`, `test_results_scratch_gt.json`) and the notebooks in
`notebooks/team2/bird_fewshot/` (`01_segment_data_predicted`, `02_gt_data`, `03_train_scratch_cnn`).

The `.keras` files are not in git: copy them to `models/bird_fewshot_scratch/weights/` before running anything.

## Training

- CNN: 4 blocks of two Conv3x3 + BatchNorm + ReLU (32, 64, 128, 256 filters) with max pooling,
  global average pooling, dropout 0.2, Dense(256). 1,240,928 parameters. The input is RGB 0-255;
  the division by 255 is the first layer of the model.
- Prototypical-network episodes (10-way, 5-shot, 5 queries per class), squared Euclidean distance.
- Adam, learning rate 1e-3 decaying (cosine) to 1e-5, 12,000 episodes (about 70 minutes on a GPU).
- Augmentation: random shift (up to 8 px), horizontal flip, brightness / colour gain. The background stays black.
- Trained on images segmented with the **ground-truth masks** of 140 species. The best checkpoint is chosen on 16
  other training species. The 39 unseen species are used only for the final evaluation.
- Species split (seed 42): 156 training species (140 fit + 16 validation) and 39 unseen species.
  See `outputs/bird_fewshot_scratch/class_split.json`.

## Results

Evaluation on the 39 unseen species, the same 500 fixed episodes (5-way, 5-shot, 5 queries per class) as the
experimental model:

| Model / images | Accuracy |
|---|---|
| from-scratch CNN, ground-truth segmented images | 0.8951 |
| **from-scratch CNN, predicted (U-Net) segmented images** | **0.8790** |
| untrained CNN (reference) | 0.2879 |

Predicted images are what the test scripts really use. Chance level for 5-way is 0.20.

Threshold: **0.3450**, calibrated on 19 unseen species (balanced accuracy 0.8445 on 3610 positive and 3610
negative pairs; optimistic, because the threshold was tuned on these pairs).

Match / No Match on the **other 20 unseen species** (not used for training, checkpoint selection, the mean
embedding or the calibration), 3800 positive and 3800 negative pairs from 20 images per species:

| Balanced accuracy | Recall (same species) | Specificity (different species) | Precision | F1 | AUC |
|---:|---:|---:|---:|---:|---:|
| 0.8325 | 0.8334 | 0.8316 | 0.8319 | 0.8327 | 0.9091 |

Script: `scripts/evaluate_threshold_heldout.py`, results in `outputs/bird_fewshot_scratch/match_heldout_results.json`.
These are estimates from sampled pairs, not a guaranteed accuracy.

## Run

```text
python scripts/individual_test.py                   # sample images in outputs/segmentation/test_images
python scripts/build_scratch_prototypes.py          # prototypes + training-species mean
python scripts/calibrate_threshold.py               # threshold (after the two files above exist)
python scripts/evaluate_threshold_heldout.py        # threshold evaluated on the 20 held-out species
```

If the segmentation model changes, rebuild the prototypes and calibrate the threshold again.

## Earlier experiment

An earlier model with a frozen ImageNet-pretrained ResNet50 feature extractor was removed from the project,
because pretrained weights without fine-tuning are not allowed. The few-shot model documented here uses no
pretrained weights.