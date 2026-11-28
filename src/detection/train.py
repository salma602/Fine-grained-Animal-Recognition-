"""Train Part C: Single-class bird detection using YOLOv8n.

Run from the project root:
    python -m src.detection.train
"""
import json
import os
import shutil
import sys
import time

from ultralytics import YOLO

from src.utils.config import PROJECT_ROOT, load_config
from src.detection.dataset import load_detection_dataset
from src.detection.model import build_detector


def main(config_path=None):
    # Load configuration
    cfg = load_config(config_path)
    dcfg = cfg.get("detection", {})
    seed = cfg.get("seed", 42)

    imgsz = dcfg.get("img_size", 640)
    epochs = dcfg.get("epochs", 15)
    batch = dcfg.get("batch_size", 32)

    models_dir = cfg.get("models_dir", "models")
    model_file = dcfg.get("model_file", "best_bird_detector.pt")
    out_model = os.path.join(models_dir, model_file)
    out_dir = os.path.dirname(out_model)
    os.makedirs(out_dir, exist_ok=True)

    output_dir = dcfg.get("output_dir", os.path.join("outputs", "detection"))
    report_dir = os.path.join(PROJECT_ROOT, output_dir)
    os.makedirs(report_dir, exist_ok=True)

    project_dir = dcfg.get("project_dir", "runs")
    run_name = dcfg.get("run_name", "bird_detection")

    # Data
    data = load_detection_dataset(cfg)
    yaml_path = data["yaml_path"]

    print("\nDataset prepared successfully.")
    print(f"Training samples: {data['train_count']}")
    print(f"Validation samples: {data['val_count']}")

  
    # n3ml finetuning l YOLO model
    model = build_detector(dcfg.get("pretrained_weights", "yolov8n.pt"))

   
    print("\nStarting training")
    # Train el model w measure el training time
    start_time = time.time()
    model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=os.path.join(PROJECT_ROOT, project_dir),
        name=run_name,
        seed=seed,
    )
    train_time = time.time() - start_time
    total = train_time / 60
    print(f"Training completed in: {total:.2f} min")

    # Save a7sn weights l el model
    run_dir = str(model.trainer.save_dir)
    shutil.copy2(model.trainer.best, out_model)
    print("Saved Model to:", out_model)

    

    # Validation metrics
    print("\nEvaluating on validation set...")
    t0 = time.time()
    metrics = YOLO(out_model).val(data=yaml_path)
    val_inference_time = time.time() - t0

    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    print(
        f"mAP50: {map50:.4f} | mAP50-95: {map50_95:.4f} | "
        f"Precision: {precision:.4f} | Recall: {recall:.4f}"
    )

    # Copy YOLO training plots & logs to outputs/detection
    artefacts = [
        "results.png",
        "results.csv",
        "args.yaml",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "BoxPR_curve.png",
        "BoxF1_curve.png",
        "val_batch0_pred.jpg",
    ]
    for fname in artefacts:
        src_file = os.path.join(run_dir, fname)
        if os.path.isfile(src_file):
            shutil.copy2(src_file, os.path.join(report_dir, fname))

    # Save training and validation results
    results = {
        "task": "Part C single-class bird detection",
        "classes": ["bird"],
        "img_size": imgsz,
        "split": {
            "train_samples": int(data["train_count"]),
            "val_samples": int(data["val_count"]),
            "train_fraction": dcfg.get("train_split", 0.8),
        },
        "epochs_run": epochs,
        "train_time_s": train_time,
        "train_time_min": total,
        "val_inference_time_s": val_inference_time,
        "val_inference_time_per_image_s": (
            metrics.speed["preprocess"] + metrics.speed["inference"] + metrics.speed["postprocess"]
        ) / 1000,
        "validation": {
            "mAP50": map50,
            "mAP50_95": map50_95,
            "precision": precision,
            "recall": recall,
        },
    }
    with open(os.path.join(out_dir, "partC_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\nTraining completed successfully!")
    print("Model saved to:", out_model)
    print("Report artefacts saved to:", report_dir)
    print("Results JSON saved to:", out_dir)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
