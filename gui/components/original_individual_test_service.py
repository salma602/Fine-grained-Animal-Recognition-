
import cv2
import numpy as np
import streamlit as st

from src.recognition.bird_matching import BirdMatcher


@st.cache_resource(show_spinner="Loading original bird matching models...")
def _load_matcher(segmenter_file):
    """`segmenter_file` is only the cache key: switching the segmenter reloads the matcher."""
    return BirdMatcher().load()


def get_matcher():
    from src.recognition.bird_matching import segmenter_model_path
    return _load_matcher(str(segmenter_model_path()))


def decode_image(data, name):
    image = cv2.imdecode(
        np.frombuffer(data, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(f"Cannot read image: {name}")

    return image


def compare_images(references, candidates):
    """
    Compare every reference image against all candidate images.
    Returns one independent output for each reference.
    """

    matcher = get_matcher()

    candidate_images = [
        (name, decode_image(data, name))
        for name, data in candidates
    ]

    all_outputs = []

    for reference_name, reference_data in references:

        reference_image = decode_image(
            reference_data,
            reference_name
        )

        output = matcher.compare(
            (reference_name, reference_image),
            candidate_images
        )

        # Convert BGR images to RGB for Streamlit
        output["anchor"]["segmented"] = cv2.cvtColor(
            output["anchor"]["segmented"],
            cv2.COLOR_BGR2RGB
        )

        for item in output["results"]:
            item["segmented"] = cv2.cvtColor(
                item["segmented"],
                cv2.COLOR_BGR2RGB
            )

        all_outputs.append(output)

    return all_outputs
