# Bird Few-Shot Recognition – detected bird crop, trained from scratch

This is the bird few-shot model of the detection branch (Part D a). It is trained from random
initialisation: **no pretrained weights** are used anywhere in this branch.

## Pipeline

```text
image -> YOLOv8 bird detection (models/detection/best_bird_detector.pt) -> bird crop
      -> RGB 128x128 -> from-scratch CNN -> 256-d embedding
      -> squared euclidean distance -> nearest prototype / nearest candidate
```

## Files

| File | In git | Purpose |
|---|---|---|
| `weights/scratch_protonet.keras` | no (`*.keras` is ignored) | the model used by the scripts and the GUI |
| `match_threshold.json` | yes | threshold and ratio for the individual test ("no match" decision) |
| `prototypes.npz` | built on first run | one prototype per species for the integrated test (from `Data/Birds/images`) |

The `.keras` file is not in git: copy it to `models/bird_fewshot_detection/weights/` before running anything.

Training notebook: `notebooks/team3/Bird_FewShot_Detected_Scratch.ipynb`.
Its cell 4 chooses the individual-test threshold on the validation species and writes `match_threshold.json`.
Training outputs: `outputs/bird_fewshot_detection/` (`scratch_test_results.json`, `scratch_training_log.json`, `match_results.json`).

## Training

- Input: the bird crops produced by the YOLO detector (`Data/cropped_birds`), resized to 128x128.
- CNN: 4 blocks of two Conv3x3 + BatchNorm + ReLU (32, 64, 128, 256 filters) with max pooling,
  global average pooling, dropout 0.2, Dense(256). 1,240,928 parameters. The input is RGB 0-255;
  the division by 255 is the first layer of the model. Same network as the segmentation branch,
  so the two branches differ only in their input.
- Prototypical-network episodes (10-way, 5 queries per class), squared euclidean distance.
  Each episode is randomly **1-shot or 5-shot**: the individual test compares the anchor with a
  single image per species (1-shot), the evaluation uses 5-shot.
- Adam, learning rate 1e-3 with cosine decay, 10,000 episodes.
- Augmentation: random shift (up to 8 px), horizontal flip, brightness.
- Species split (seed 42): 156 training species (140 fit + 16 validation) and 39 unseen species.
  The best checkpoint is chosen on the 16 validation species. The 39 unseen species are used only
  for the final evaluation.

## Results

Evaluation on the 39 unseen species, the same 500 fixed episodes (5-way, 5-shot, 5 queries per class)
as the other bird few-shot experiments:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| **from-scratch CNN, detected crops** | **0.8454** | 0.8483 | 0.8469 | 0.8472 |

Best validation accuracy 0.8248 (episode 10,000); training time 53.6 min on a Kaggle T4 GPU;
testing time 1.8 ms per query.

Individual test (anchor vs 3-8 candidates, one image each, 20,000 simulated tests, half of them with
no matching species). The threshold and ratio are chosen on the 16 validation species
(notebook cell 4): the pair that finds the most true matches while still
answering "no match" correctly in at least 75% of the validation tests without a match. Measured on
the 39 unseen test species:

| Measured on the 39 test species | Value |
|---|---:|
| Nearest candidate is correct (match exists) | 0.7273 |
| Correct when a match exists | 0.4667 |
| Correct when there is no match | 0.7350 |
| Overall accuracy with threshold + ratio | 0.6014 |

Threshold: **3.087**, ratio 0.70 (`match_threshold.json`). Full numbers:
`outputs/bird_fewshot_detection/match_results.json`. These are estimates from sampled tests,
not a guaranteed accuracy.

Same pair test as the segmentation branch (`outputs/bird_fewshot_scratch/match_heldout_results.json`:
two images, same species or not; threshold chosen on the validation species, measured on the test
species): **balanced accuracy 0.8300, AUC 0.9063** (segmentation branch: 0.8325, AUC 0.909).

## Run

```text
python scripts/individual_test_detection.py --anchor anchor.jpg --candidates unseen_folder/
python scripts/integrated_test.py --input test_images/ --output out/
```

The GUI uses the same code (`src/recognition/individual_bird_matcher.py`): page *Individual Test*,
method *New - YOLO + from-scratch CNN + ProtoNet*.
