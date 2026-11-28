"""Part C model: YOLOv8n object detector for single-class bird localization."""
import os
from ultralytics import YOLO


def load_detector(weights_path="models/detection/best_bird_detector.pt"):
    """Load pretrained YOLOv8n architecture for single-class bird fine-tuning."""
    # n3ml finetuning l YOLO model
    model = YOLO(pretrained_weights)
    return model


def load_detector(weights_path="models/detection/best_bird_detector.pt"):
    """Load fine-tuned YOLOv8n bird detector weights for evaluation and inference."""
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Trained detector weights not found at: {weights_path}\n"
            f"Place 'best_bird_detector.pt' inside the models/ folder "
            f"(or run src/detection/train.py first)."
        )
    return YOLO(weights_path)
