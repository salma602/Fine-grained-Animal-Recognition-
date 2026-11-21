
from src.pipeline.animal_pipeline import AnimalPipeline


# ==========================================
# Mock Models
# ==========================================

class MockClassifier:
    def predict(self, image):
        return {
            "class": "Bird",
            "confidence": 0.95
        }


class MockDetector:
    def predict(self, image):
        return [
            {
                "bbox": [10, 20, 100, 120],
                "confidence": 0.92,
                "crop": "bird_crop_1"
            },
            {
                "bbox": [120, 30, 200, 140],
                "confidence": 0.88,
                "crop": "bird_crop_2"
            }
        ]


class MockSegmenter:
    def predict(self, image):
        return "mock_segmentation_mask"


class MockBirdRecognizer:
    def predict(self, image, **kwargs):
        return {
            "subclass": "Acadian_Flycatcher",
            "similarity": 0.91
        }


class MockCatDogRecognizer:
    def predict(self, image, **kwargs):

        if "dog" in image:
            return {
                "subclass": "Beagle",
                "similarity": 0.94
            }

        return {
            "subclass": "Persian_Cat",
            "similarity": 0.93
        }


# ==========================================
# Mock Segmentation Transform
# ==========================================

def mock_segmentation_transform(original_image, segmentation):
    return "segmented_bird_image"


# ==========================================
# Test 1: Bird + Detection
# ==========================================

def test_bird_pipeline():

    pipeline = AnimalPipeline(
        classifier=MockClassifier(),
        detector=MockDetector(),
        bird_recognizers={
            "detection": MockBirdRecognizer()
        }
    )

    result = pipeline.run(
        image="original_image",
        bird_recognition_mode="detection"
    )

    print("\n========== Bird + Detection ==========")
    print(result)

    assert result["animal_classification"]["class"] == "Bird"
    assert len(result["detection"]) == 2
    assert len(result["fine_grained_recognition"]) == 2

    print("Bird detection pipeline test passed!")


# ==========================================
# Test 2: Bird + Segmentation
# ==========================================

def test_bird_segmentation_pipeline():

    pipeline = AnimalPipeline(
        classifier=MockClassifier(),
        segmenter=MockSegmenter(),
        bird_recognizers={
            "segmentation": MockBirdRecognizer()
        },
        segmentation_transform=mock_segmentation_transform
    )

    result = pipeline.run(
        image="original_image",
        bird_recognition_mode="segmentation"
    )

    print("\n========== Bird + Segmentation ==========")
    print(result)

    assert result["animal_classification"]["class"] == "Bird"
    assert result["segmentation"] == "mock_segmentation_mask"
    assert result["fine_grained_recognition"]["subclass"] == "Acadian_Flycatcher"

    print("Bird segmentation pipeline test passed!")


# ==========================================
# Test 3: Cat + Original Image
# ==========================================

def test_cat_original_pipeline():

    classifier = MockClassifier()
    classifier.predict = lambda image: {
        "class": "Cat",
        "confidence": 0.96
    }

    pipeline = AnimalPipeline(
        classifier=classifier,
        cat_dog_recognizer=MockCatDogRecognizer()
    )

    result = pipeline.run(
        image="original_cat_image",
        cat_dog_recognition_input="original"
    )

    print("\n========== Cat + Original Image ==========")
    print(result)

    assert result["animal_classification"]["class"] == "Cat"
    assert result["segmentation"] is None
    assert result["fine_grained_recognition"]["subclass"] == "Persian_Cat"

    print("Cat original pipeline test passed!")


# ==========================================
# Test 4: Dog + Original Image
# ==========================================

def test_dog_original_pipeline():

    classifier = MockClassifier()
    classifier.predict = lambda image: {
        "class": "Dog",
        "confidence": 0.97
    }

    pipeline = AnimalPipeline(
        classifier=classifier,
        cat_dog_recognizer=MockCatDogRecognizer()
    )

    result = pipeline.run(
        image="original_dog_image",
        cat_dog_recognition_input="original"
    )

    print("\n========== Dog + Original Image ==========")
    print(result)

    assert result["animal_classification"]["class"] == "Dog"
    assert result["segmentation"] is None
    assert result["fine_grained_recognition"]["subclass"] == "Beagle"

    print("Dog original pipeline test passed!")


# ==========================================
# Test 5: Cat + Segmented Image
# ==========================================

def test_cat_segmented_pipeline():

    pipeline = AnimalPipeline(
        classifier=MockClassifierWithCat(),
        segmenter=MockSegmenter(),
        cat_dog_recognizer=MockCatDogRecognizer(),
        segmentation_transform=mock_segmentation_transform
    )

    result = pipeline.run(
        image="original_cat_image",
        cat_dog_recognition_input="segmented"
    )

    print("\n========== Cat + Segmented Image ==========")
    print(result)

    assert result["animal_classification"]["class"] == "Cat"
    assert result["segmentation"] == "mock_segmentation_mask"
    assert result["fine_grained_recognition"]["subclass"] == "Persian_Cat"

    print("Cat segmented pipeline test passed!")


# ==========================================
# Helper Class
# ==========================================

class MockClassifierWithCat:
    def predict(self, image):
        return {
            "class": "Cat",
            "confidence": 0.96
        }


# ==========================================
# Run All Tests
# ==========================================

if __name__ == "__main__":

    test_bird_pipeline()
    test_bird_segmentation_pipeline()
    test_cat_original_pipeline()
    test_dog_original_pipeline()
    test_cat_segmented_pipeline()

    print("\nAll pipeline tests passed successfully!")
