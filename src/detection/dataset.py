"""Part C data: Single-class bird detection labels in YOLO format.

Label values:
    0 = bird (normalized center coordinates: class_id xc yc w h)

Each species folder under images/ has a matching annotations folder under
bboxes/ with .txt files containing xyxy pixel coordinates. This module
validates the directory layout, performs an 80/20 train/validation split,
converts bounding boxes to normalized YOLO format, and writes birds.yaml.
"""
import os
import random
import shutil

from PIL import Image


def _check_dataset_layout(data_dir):
    for sub in ("images", "bboxes"):
        sub_dir = os.path.join(data_dir, sub)
        if not os.path.isdir(sub_dir):
            raise FileNotFoundError(
                f"Expected folder not found: {sub_dir}\n"
                f"Put the bird detection dataset so that <project>/Data/Bird/images "
                f"and <project>/Data/birds-detection/bboxes exist (or set detection.dataset_dir "
                f"in config/config.yaml)."
            )


def load_detection_dataset(cfg=None):
    """Prepare YOLO-formatted bird detection dataset and split 80/20.

    Reads paths and seed from cfg (config/config.yaml) with safe defaults,
    prefixes filenames with species names to avoid collisions across 195
    folders, and returns a dict with dataset paths and split counts.
    """
    cfg = cfg or {}
    dcfg = cfg.get("detection", {})
    seed = cfg.get("seed", 42)
    train_split = dcfg.get("train_split", 0.8)

    base_dir = cfg.get("dataset_dir", "Data")
    Data = dcfg.get("dataset_dir", os.path.join(base_dir, "Bird"))
    YOLO_DIR = dcfg.get("yolo_dir", os.path.join(base_dir, "yolo_birds"))
    yaml_path = dcfg.get("yaml_path", os.path.join(base_dir, "birds.yaml"))

    _check_dataset_layout(Data)

    image_dir = os.path.join(Data, "images")
    bboxes_dir = os.path.join(Data, "bboxes")
    
    shutil.rmtree(YOLO_DIR, ignore_errors=True)
    for split in ["train", "val"]:
        os.makedirs(f"{YOLO_DIR}/images/{split}", exist_ok=True)
        os.makedirs(f"{YOLO_DIR}/labels/{split}", exist_ok=True)

    # Collect el matching pairs
    pairs = []
    for species in sorted(os.listdir(image_dir)):
        speciesImgDir = os.path.join(image_dir, species)
        speciesBoxDir = os.path.join(bboxes_dir, species)
        if not os.path.isdir(speciesImgDir) or not os.path.isdir(speciesBoxDir):
            continue

        for img_name in sorted(os.listdir(speciesImgDir)):
            if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem = os.path.splitext(img_name)[0]
            box_path = os.path.join(speciesBoxDir, stem + ".txt")
            if os.path.exists(box_path):
                pairs.append((species, os.path.join(speciesImgDir, img_name), box_path))

    if not pairs:
        raise RuntimeError(
            f"No image/bbox pairs found under {Data}. "
            "Check that bboxes/ mirrors images/ with matching .txt filenames."
        )

    # Train w Validation split
   random.Random(seed).shuffle(pairs)
    split_idx = int(train_split * len(pairs))
    splits = {"train": pairs[:split_idx], "val": pairs[split_idx:]}

    # Convert el xyxy pixel coordinates l normalized YOLO format
    counts = {"train": 0, "val": 0}
    for split_name, items in splits.items():
        for species, img_path, box_path in items:
            with Image.open(img_path) as im:
                w, h = im.size

            yolo_lines = []
            with open(box_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 4:
                        continue
                    x1, y1, x2, y2 = map(float, parts[:4])
                    x1, y1 = max(0.0, min(x1, w)), max(0.0, min(y1, h))
                    x2, y2 = max(0.0, min(x2, w)), max(0.0, min(y2, h))
                    if x2 <= x1 or y2 <= y1:
                        continue

                    xc = ((x1 + x2) / 2.0) / w
                    yc = ((y1 + y2) / 2.0) / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h
                    yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            if not yolo_lines:
                continue

            new_name = f"{species}_{os.path.splitext(os.path.basename(img_path))[0]}"
            ext = os.path.splitext(img_path)[1].lower()
            dst_img = f"{YOLO_DIR}/images/{split_name}/{new_name}{ext}"
            try:
                os.symlink(os.path.abspath(img_path), dst_img)
            except OSError:
                shutil.copy2(img_path, dst_img)

            with open(f"{YOLO_DIR}/labels/{split_name}/{new_name}.txt", "w") as out_f:
                out_f.write("\n".join(yolo_lines) + "\n")
            counts[split_name] += 1

    yaml = (
        f"path: {os.path.abspath(YOLO_DIR)}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names: ['bird']\n"
    )
    os.makedirs(os.path.dirname(os.path.abspath(yaml_path)), exist_ok=True)
    with open(yaml_path, "w") as yf:
        yf.write(yaml)

    print(f"Detection split -> train: {counts['train']} | validation: {counts['val']}")

    return {
        "yaml_path": yaml_path,
        "yolo_dir": YOLO_DIR,
        "train_count": counts["train"],
        "val_count": counts["val"],
    }


if __name__ == "__main__":
    load_detection_dataset()
