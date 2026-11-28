
import os
import cv2

from src.segmentation import segment_image

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def preprocess_dataset(input_dir, output_dir, seg_model, overwrite=False):
    """
    Segment all bird images while preserving class folders.
    Existing output images are skipped unless overwrite=True.
    """

    os.makedirs(output_dir, exist_ok=True)

    processed = 0
    skipped = 0
    failed = 0

    for class_name in sorted(os.listdir(input_dir)):
        class_input = os.path.join(input_dir, class_name)

        if not os.path.isdir(class_input):
            continue

        class_output = os.path.join(output_dir, class_name)
        os.makedirs(class_output, exist_ok=True)

        for filename in sorted(os.listdir(class_input)):
            if not filename.lower().endswith(IMAGE_EXTENSIONS):
                continue

            image_path = os.path.join(class_input, filename)
            output_path = os.path.join(class_output, filename)

            if os.path.exists(output_path) and not overwrite:
                skipped += 1
                continue

            try:
                _, _, segmented_image = segment_image(
                    image_path, seg_model
                )

                success = cv2.imwrite(output_path, segmented_image)

                if success:
                    processed += 1
                else:
                    failed += 1

            except Exception as error:
                failed += 1
                print(f"Failed: {image_path}")
                print(f"Reason: {error}")

    print("\nPreprocessing Summary")
    print(f"Processed: {processed}")
    print(f"Skipped: {skipped}")
    print(f"Failed: {failed}")


if __name__ == "__main__":
    print("Import this function and call it with your dataset paths and model.")
