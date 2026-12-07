
from typing import Any, Callable, Dict, Optional


class AnimalPipeline:
    """Coordinates all animal recognition models."""

    def __init__(
        self,
        classifier: Any,
        segmenter: Optional[Any] = None,
        detector: Optional[Any] = None,
        bird_recognizers: Optional[Dict[str, Any]] = None,
        cat_dog_recognizer: Optional[Any] = None,
        segmentation_transform: Optional[Callable] = None
    ):
        self.classifier = classifier
        self.segmenter = segmenter
        self.detector = detector
        self.bird_recognizers = bird_recognizers or {}
        self.cat_dog_recognizer = cat_dog_recognizer
        self.segmentation_transform = segmentation_transform

    def run(
        self,
        image: Any,
        bird_recognition_mode: str = "detection",
        cat_dog_recognition_input: str = "original"
    ) -> Dict[str, Any]:

        result = {
            "animal_classification": None,
            "segmentation": None,
            "detection": None,
            "fine_grained_recognition": None
        }

        # 1. Animal classification
        classification = self.classifier.predict(image)

        if not isinstance(classification, dict):
            raise TypeError("Classifier must return a dictionary.")

        animal_class = classification.get("class")

        if animal_class not in {"Bird", "Cat", "Dog"}:
            raise ValueError(f"Unsupported animal class: {animal_class}")

        result["animal_classification"] = classification

        # 2. Segmentation
        segmentation = None

        if self.segmenter is not None:
            segmentation = self.segmenter.predict(image)
            result["segmentation"] = segmentation

        # 3. Fine-grained recognition
        if animal_class == "Bird":
            return self._process_bird(
                image, result, segmentation, bird_recognition_mode
            )

        return self._process_cat_dog(
            image, result, segmentation, cat_dog_recognition_input, animal_class
        )

    def _process_bird(self, image, result, segmentation, mode):

        if mode == "both":
            # Integrated test: recognise the detected crop AND the segmented bird.
            # fine_grained_recognition = {"detection": [...], "segmentation": {...}}
            by_detection = self._process_bird(image, {}, segmentation, "detection")
            by_segmentation = self._process_bird(image, {}, segmentation, "segmentation")
            result["detection"] = by_detection["detection"]
            result["fine_grained_recognition"] = {
                "detection": by_detection["fine_grained_recognition"],
                "segmentation": by_segmentation["fine_grained_recognition"],
            }
            return result

        if mode == "detection":

            if self.detector is None:
                raise RuntimeError("Bird detector is not available.")

            recognizer = self.bird_recognizers.get("detection")

            if recognizer is None:
                raise RuntimeError("Bird detection recognizer is not available.")

            detections = self.detector.predict(image)
            result["detection"] = detections

            recognitions = []

            for detection in detections:
                if not isinstance(detection, dict) or "crop" not in detection:
                    raise ValueError("Each detection must contain a crop.")

                recognition = recognizer.predict(detection["crop"])

                recognitions.append({
                    "detection": detection,
                    "recognition": recognition
                })

            result["fine_grained_recognition"] = recognitions

        elif mode == "segmentation":

            if segmentation is None:
                raise RuntimeError("Segmentation model is not available.")

            recognizer = self.bird_recognizers.get("segmentation")

            if recognizer is None:
                raise RuntimeError("Bird segmentation recognizer is not available.")

            segmented_image = self._create_segmented_image(
                image, segmentation
            )

            result["fine_grained_recognition"] = recognizer.predict(
                segmented_image
            )

        else:
            raise ValueError("Bird mode must be detection, segmentation or both.")

        return result

    def _process_cat_dog(
        self, image, result, segmentation, recognition_input, animal_class=None
    ):

        if self.cat_dog_recognizer is None:
            raise RuntimeError("Cat/Dog recognizer is not available.")

        if recognition_input == "both":
            # Integrated test: recognise the original image AND the segmented animal.
            # fine_grained_recognition = {"original": {...}, "segmented": {...}}
            by_original = self._process_cat_dog(image, {}, segmentation, "original", animal_class)
            by_segmented = self._process_cat_dog(image, {}, segmentation, "segmented", animal_class)
            result["fine_grained_recognition"] = {
                "original": by_original["fine_grained_recognition"],
                "segmented": by_segmented["fine_grained_recognition"],
            }
            return result

        if recognition_input == "original":
            recognizer_image = image

        elif recognition_input == "segmented":

            if segmentation is None:
                raise RuntimeError("Segmentation model is not available.")

            recognizer_image = self._create_segmented_image(
                image, segmentation
            )

        else:
            raise ValueError("Input must be original, segmented or both.")

        # parent / segmented are optional hints (recognisers accept **kwargs):
        # the breed is chosen only among the animal's own breeds, with the model
        # that matches the input type.
        result["fine_grained_recognition"] = (
            self.cat_dog_recognizer.predict(
                recognizer_image,
                parent=animal_class.lower() if animal_class else None,
                segmented=recognition_input == "segmented",
            )
        )

        return result

    def _create_segmented_image(self, original_image, segmentation):

        if self.segmentation_transform is None:
            raise RuntimeError("Segmentation transform is not provided.")

        return self.segmentation_transform(original_image, segmentation)
