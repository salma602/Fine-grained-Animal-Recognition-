
import streamlit as st
import numpy as np
import cv2

from gui.components.image_upload import upload_image
from gui.components.result_display import show_classification_result
from gui.styles import page_header, step_label

from src.classification.predict import classify_parent


page_header(
    "🐾",
    "Animal Classification",
    "Upload an image and the system tells you whether it shows a bird, a cat, or a dog.",
)

# Store the latest classification result
if "classification_result" not in st.session_state:
    st.session_state.classification_result = None


left, right = st.columns(2, gap="medium")

with left:
    with st.container(border=True):

        step_label("1. Upload image")

        image = upload_image("Upload an animal image")

        if image is not None:

            if st.button(
                "Run classification",
                type="primary",
                use_container_width=True
            ):

                try:
                    # PIL image is RGB, but classify_parent expects BGR
                    image_rgb = np.array(image)
                    image_bgr = cv2.cvtColor(
                        image_rgb,
                        cv2.COLOR_RGB2BGR
                    )

                    # Run the trained Part A model
                    label, probabilities = classify_parent(
                        image_bgr,
                        return_probs=True
                    )

                    # Get the highest class probability
                    confidence = max(probabilities.values())

                    st.session_state.classification_result = {
                        "class": label,
                        "confidence": confidence,
                        "probabilities": probabilities
                    }

                    st.success("Classification completed successfully!")

                except Exception as e:
                    st.error(f"Classification failed: {e}")


with right:
    with st.container(border=True):

        show_classification_result(
            st.session_state.classification_result
        )

        result = st.session_state.classification_result

        if result is not None:
            st.markdown("### Class probabilities")

            for animal, probability in result["probabilities"].items():
                st.write(
                    f"**{animal}:** {probability * 100:.2f}%"
                )
                st.progress(float(probability))
