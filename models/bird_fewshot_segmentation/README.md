# Bird Few-Shot Recognition – Segmentation Branch

## Overview
This module implements the segmented bird few-shot recognition branch.

It uses a trained multi-class segmentation model to isolate the bird from the background, extracts image features, and uses a few-shot embedding model to compare bird images.

## Project Structure

```text
bird_fewshot_segmentation/
│
├── notebooks/
│   └── Bird_FewShot_Original_vs_Segmented (1).ipynb
│
├── src/
│   ├── segmentation.py
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── fewshot_model.py
│   └── evaluation.py
│
├── weights/
│   ├── partB_segmenter.keras
│   └── predicted_segmented_protonet_embedding.
├── results/
│   ├── original_test_results.json
│   ├── predicted_segmented_test_results.json
│   ├── ground_truth_segmented_test_results.json
│   ├── predicted_segmented_training_log.json
│   ├── ground_truth_segmented_training_log.json
│   └── test_episode_plan.json
keras
│
├── test_images/
│   ├── anchor.jpg
│   ├── candidate1.jpg
│   ├── candidate2.jpg
│   └── candidate3.jpg
│
├── test_output/
│   ├── predicted_mask.png
│   └── segmented_bird.jpg
│
├── threshold.txt
└── README.md
```

## Workflow

1. **Image Segmentation:** Load the trained segmentation model and generate a predicted mask for the bird.
2. **Image Preprocessing:** Keep the bird pixels and replace the background with black.
3. **Feature Extraction:** Use a pretrained ResNet50 model to extract 2048-dimensional image features.
4. **Few-Shot Embedding:** Pass the extracted features through the trained embedding model to obtain 256-dimensional embeddings.
5. **Similarity Comparison:** Calculate cosine similarity between the anchor image and candidate images.
6. **Matching Decision:** Compare similarity scores with the calibrated threshold to identify potential matches.

## Models

- Segmentation model: `partB_segmenter.keras`
- Few-shot embedding model: `predicted_segmented_protonet_embedding.keras`
- Feature extractor: ResNet50 pretrained on ImageNet.

## Individual Testing

The individual test script is located at:

```text
tests/test_individual.py
```

To run it, activate the project virtual environment and execute the following command from the repository root:

```bash
python tests/test_individual.py
```

The script:
- Takes one anchor image and multiple candidate images.
- Segments each image.
- Extracts embeddings.
- Calculates cosine similarity.
- Ranks candidates by similarity.
- Uses the threshold stored in `threshold.txt` to report Potential Match or No Match.

## Threshold

The calibrated threshold is stored in:

```text
threshold.txt
```

Current threshold: `0.4850`

It was calibrated using positive and negative image pairs from 19 validation classes. It is an experimental decision threshold, not a guaranteed classification accuracy.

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

The project uses Python, TensorFlow, OpenCV, NumPy, and scikit-learn.

## Notes

- The segmentation model is provided by the multi-class segmentation branch.
- The notebook contains the experiments comparing original, predicted segmented, and ground-truth segmented images.
- The `test_images` folder contains sample images for individual testing.
- The `test_output` folder contains sample segmentation outputs.
