# Bird Few-Shot Recognition – Segmentation Branch
> **Experimental model (pretrained).** This folder contains the earlier few-shot model that uses an
> ImageNet-pretrained ResNet50 as a frozen feature extractor. It is kept only as a separate experiment
> and is **not** used by `scripts/individual_test.py` or by the segmentation branch of
> `scripts/integrated_test.py`. The required model, trained from scratch, is documented in
> `models/bird_fewshot_scratch/README.md`.

## Overview
This module implements the segmented bird few-shot recognition branch.

It uses a trained multi-class segmentation model to isolate the bird from the background, extracts image features, and uses a few-shot embedding model to compare bird images.

It is a **few-shot matching** system: it checks whether candidate bird images look like an anchor (reference) image. It is not a fully automatic species classifier.

## Project Structure

The files of this branch are spread over the shared project structure:

```text
Fine-Grained-Animal-Recognition-/
│
├── models/bird_fewshot_segmentation/
│   ├── weights/
│   │   ├── U-Net_segmenter.keras
│   │   └── predicted_segmented_protonet_embedding.keras
│   ├── threshold.txt
│   └── README.md
│
├── src/segmentation/
│   ├── segmentation.py
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── fewshot_model.py
│   ├── evaluation.py
│   └── Bird_FewShot_Original_vs_Segmented (1).ipynb
│
├── scripts/
│   ├── individual_test.py
│   └── calibrate_threshold.py
│
├── gui/
│   ├── pages/4_Individual_Test.py
│   └── components/
│       ├── bird_fewshot_service.py
│       └── bird_fewshot_display.py
│
└── outputs/segmentation/
    ├── original_test_results.json
    ├── predicted_segmented_test_results.json
    ├── ground_truth_segmented_test_results.json
    ├── predicted_segmented_training_log.json
    ├── ground_truth_segmented_training_log.json
    ├── test_episode_plan.json
    ├── test_images/        (anchor.jpg, candidate1-3.jpg)
    └── test_output/        (predicted_mask.png, segmented_bird.jpg)
```

`src/segmentation/` is shared with the multi-class segmentation branch (`dataset.py`, `model.py`, `predict.py`, `postprocess.py`, ...). Those files belong to the other team and are not part of this branch.

## Workflow

1. **Image Segmentation:** Load the trained segmentation model and generate a predicted mask for the bird.
2. **Image Preprocessing:** Keep the bird pixels and replace the background with black.
3. **Feature Extraction:** Use a pretrained ResNet50 model to extract 2048-dimensional image features.
4. **Few-Shot Embedding:** Pass the extracted features through the trained embedding model to obtain 256-dimensional embeddings.
5. **Similarity Comparison:** Calculate cosine similarity between the anchor image and candidate images.
6. **Matching Decision:** Compare similarity scores with the calibrated threshold to identify potential matches (**Potential Match** / **No Match**).

## Models

- Segmentation model: `U-Net_segmenter.keras`
- Few-shot embedding model: `predicted_segmented_protonet_embedding.keras`
- Feature extractor: ResNet50 pretrained on ImageNet.

The `*.keras` files are ignored by git (see `.gitignore`), so they must be shared separately and placed in `models/bird_fewshot_segmentation/weights/`.

## Streamlit GUI

The pipeline is available in the existing Streamlit app, on the **Individual Test** page:

```bash
streamlit run app.py
```

1. Upload one reference (anchor) image.
2. Upload one or more images to compare.
3. Click **Run individual test**.

Each image is shown with its segmented bird, its cosine similarity (a raw score, not a probability), and the result: Potential Match or No Match.

The matching logic is in `src/recognition/bird_matching.py` (no GUI code, shared with the test script). The GUI only wraps it: `gui/components/bird_fewshot_service.py` (model caching, bytes/RGB conversion) and `gui/components/bird_fewshot_display.py` (display).

## Individual Testing

`scripts/individual_test.py` now runs the required from-scratch model. The options below are those of the script; this folder's ResNet50 model is no longer used by it.

```bash
python scripts/individual_test.py --anchor anchor.jpg --candidates unseen_folder/
python scripts/individual_test.py --anchor anchor.jpg --candidates c1.jpg c2.jpg --output results/
```

`--candidates` takes image files and/or folders. With no arguments the script runs the samples in `outputs/segmentation/test_images/`.

The script:
- Segments the anchor and every candidate with `models/segmentation/U-Net_segmenter.keras` (bird class only).
- Extracts embeddings and calculates cosine similarity.
- Ranks candidates by similarity.
- Reports the best match, or **no match** if no candidate reaches the threshold in `threshold.txt` (override with `--threshold`).
- With `--output`, saves `results.json` and the segmented images.

## Threshold

The calibrated threshold is stored in:

```text
models/bird_fewshot_segmentation/threshold.txt
```

Threshold of this experimental model: `0.4850` (the required from-scratch model uses `0.3450`, see `models/bird_fewshot_scratch/README.md`).

It was calibrated with `scripts/calibrate_threshold.py`, using positive and negative image pairs from 19 validation classes. It is an experimental decision threshold, not a guaranteed classification accuracy.

## Experimental Results

Few-shot evaluation results:

| Input Images | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Original Images | 82.23% | 82.52% | 82.48% | 82.41% |
| Predicted Segmented Images | 79.32% | 79.70% | 79.76% | 79.61% |
| Ground Truth Segmented Images | 80.22% | 80.57% | 80.54% | 80.46% |

These results compare few-shot recognition using different image inputs.

## Requirements

Install the project dependencies using:

```bash
pip install -r requirements.txt
```

The project uses Python, TensorFlow, OpenCV, NumPy, scikit-learn, and Streamlit.

## Notes

- The segmentation model is provided by the multi-class segmentation branch. This branch keeps only the bird class (label 1) from its predicted mask.
- The notebook contains the experiments comparing original, predicted segmented, and ground-truth segmented images.
- The `outputs/segmentation/test_images` folder contains sample images for individual testing.
- The `outputs/segmentation/test_output` folder contains sample segmentation outputs.
- The first run downloads the ImageNet weights of ResNet50, so it needs an internet connection.