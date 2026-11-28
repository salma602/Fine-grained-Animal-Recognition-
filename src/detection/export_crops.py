"""Part C export: crop detected birds (one folder per species) for the few-shot model.

Run from the project root:
    python -m src.detection.export_crops
"""
import os
import shutil

import cv2

from src.utils.config import load_config
from src.detection.model import load_detector


def export_crops(cfg=None):
    cfg = cfg or load_config()
    dcfg = cfg.get("detection", {})
    base_dir = cfg.get("dataset_dir", "Data")

    image_dir = os.path.join(dcfg.get("dataset_dir", os.path.join(base_dir, "Bird")), "images")
    crops_dir = dcfg.get("crops_dir", os.path.join(base_dir, "cropped_birds"))
    conf = dcfg.get("conf", 0.25)
    weights = os.path.join(cfg.get("models_dir", "models"),
                           dcfg.get("model_file", "detection/best_bird_detector.pt"))

    shutil.rmtree(crops_dir, ignore_errors=True)
    model = load_detector(weights)

    total, noDetection = 0, 0
    for species in sorted(os.listdir(image_dir)):
        in_dir = os.path.join(image_dir, species)
        if not os.path.isdir(in_dir):
            continue
        out_dir = os.path.join(crops_dir, species)
        os.makedirs(out_dir, exist_ok=True)

        for res in model.predict(source=in_dir, conf=conf, stream=True, verbose=False):
            img = res.orig_img  # BGR
            h, w = img.shape[:2]
            crop = img

            if res.boxes is not None and len(res.boxes) > 0:
                i = int(res.boxes.conf.argmax())
                x1, y1, x2, y2 = map(int, res.boxes.xyxy[i].tolist())
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    crop = img[y1:y2, x1:x2]
                else:
                    noDetection += 1
            else:
                noDetection += 1

            cv2.imwrite(os.path.join(out_dir, os.path.basename(res.path)), crop)
            total += 1

    shutil.make_archive(crops_dir, "zip", crops_dir)
    print(f"Saved {total} cropped images | without Detection (full image kept): {noDetection}")
    print(f"Zip saved to: {crops_dir}.zip")


if __name__ == "__main__":
    export_crops()
