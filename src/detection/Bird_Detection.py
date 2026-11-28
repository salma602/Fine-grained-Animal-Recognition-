import os
import random
import shutil
import time
from PIL import Image
from ultralytics import YOLO


def detect_and_crop_image(image_path, weights_path="models/best_bird_detector.pt", conf=0.25):
    model = YOLO(weights_path)
    results = model.predict(source=image_path, conf=conf, verbose=False)

    with Image.open(image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        res = results[0]

        if res.boxes is not None and len(res.boxes) > 0:
            best_idx = int(res.boxes.conf.argmax())
            x1, y1, x2, y2 = map(int, res.boxes.xyxy[best_idx].tolist())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                return im.crop((x1, y1, x2, y2))
        return im


if __name__ == "__main__":
    #step1: Data Preparation
    Data = "/kaggle/input/datasets/farahmostafa1/birds-detection"
    image_dir = os.path.join(Data, "images")
    bboxes_dir = os.path.join(Data, "bboxes")

    YOLO_DIR = "/kaggle/working/yolo_birds"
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

    # Train w Validation split
    random.seed(42)
    random.shuffle(pairs)
    split_idx = int(0.8 * len(pairs))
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
            os.symlink(img_path, f"{YOLO_DIR}/images/{split_name}/{new_name}{ext}")
            with open(f"{YOLO_DIR}/labels/{split_name}/{new_name}.txt", "w") as out_f:
                out_f.write("\n".join(yolo_lines) + "\n")
            counts[split_name] += 1

    yaml = (
        f"path: {YOLO_DIR}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names: ['bird']\n"
    )
    with open("/kaggle/working/birds.yaml", "w") as yf:
        yf.write(yaml)

    print(f"Train Images: {counts['train']} | Validate Images: {counts['val']}")

    # step2: Model Training 
    # n3ml finetuning l YOLO model
    model = YOLO("yolov8n.pt")

    # measure el training time
    start_time = time.time()
    res = model.train(
        data="/kaggle/working/birds.yaml",
        epochs=15,
        imgsz=640,
        batch=32,
        project="/kaggle/working/runs",
        name="bird_detection",
        seed=42
    )
    total = (time.time() - start_time) / 60
    print(f"Training completed in: {total:.2f} min")

    # Save a7sn weights l el model
    Best_weights = "/kaggle/working/runs/bird_detection/weights/best.pt"
    shutil.copy2(Best_weights, "/kaggle/working/best_bird_detector.pt")
    print("Saved Model to: /kaggle/working/best_bird_detector.pt")

    # step3: Model Evaluation
    metrics = YOLO("/kaggle/working/best_bird_detector.pt").val(data="/kaggle/working/birds.yaml")
    print(f"mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f} | "
          f"Precision: {metrics.box.mp:.4f} | Recall: {metrics.box.mr:.4f}")

    # step4: Crop w Compress
    model = YOLO("/kaggle/working/best_bird_detector.pt")

    image_dir = "/kaggle/input/datasets/farahmostafa1/birds-detection/images"
    cropped_dir = "/kaggle/working/cropped_birds"

    total_saved = 0
    NoDetection = 0

    # Crop detected birds
    for species in sorted(os.listdir(image_dir)):
        speciesInDir = os.path.join(image_dir, species)
        if not os.path.isdir(speciesInDir):
            continue

        speciesOutDir = os.path.join(cropped_dir, species)
        os.makedirs(speciesOutDir, exist_ok=True)

        results = model.predict(source=speciesInDir, conf=0.25, stream=True, verbose=False)
        for res in results:
            with Image.open(res.path) as im:
                im = im.convert("RGB")
                w, h = im.size

                if res.boxes is not None and len(res.boxes) > 0:
                    best_idx = int(res.boxes.conf.argmax())
                    x1, y1, x2, y2 = map(int, res.boxes.xyxy[best_idx].tolist())
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    out_im = im.crop((x1, y1, x2, y2)) if (x2 > x1 and y2 > y1) else im
                else:
                    out_im = im
                    NoDetection += 1

                out_im.save(os.path.join(speciesOutDir, os.path.basename(res.path)))
                total_saved += 1

    # Compress el cropped folders
    shutil.make_archive("/kaggle/working/cropped_birds", "zip", cropped_dir)
    print(f"Saved {total_saved} cropped images | without detection : {NoDetection}")
    print("Zip saved to: /kaggle/working/cropped_birds.zip")
