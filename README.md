# Fine-grained-Animal-Recognition-
A Deep Learning-based Fine-Grained Animal Recognition system for classifying animals (Birds, Cats, and Dogs), performing semantic segmentation and bird object detection, and recognizing animal subcategories using few-shot learning.


## Test scripts

Both run on new (unseen) data. The logic is in `src/`; `gui/` only calls it.

```bash
# Integrated pipeline: classify -> segmentation / detection -> subclass
python scripts/integrated_test.py --input test_images/ --output results/

# Individual test: anchor bird vs N unseen images (best match or "no match")
python scripts/individual_test.py --anchor anchor.jpg --candidates unseen_folder/
```

`integrated_test.py` writes, per image, `<name>.txt` (line 1: bird/cat/dog; line 2: subclass from the detected bird crop, or for cat/dog `<from original image>,<from segmented image>` using the Part B mask; birds also line 3 with the subclass from the segmented bird), `<name>_detection.png` (birds) and `<name>_segmentation.png`.

Model files (not in git): `models/segmentation/U-Net_segmenter.keras`, `models/classification/partA_classifier.keras`, `models/detection/best_bird_detector.pt`, the few-shot embedding models and the cat/dog models `models/cat_dog_recognition/cls_original.pth` and `cls_segmented_gt.pth` (see `bird_recognition` and `cat_dog_recognition` in `config/config.yaml`). A recogniser whose file is missing outputs `unknown`.

Unit tests (mock models, no weights needed): `python -m pytest tests`
