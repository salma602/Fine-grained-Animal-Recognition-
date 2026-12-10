import streamlit as st

from gui.components.image_upload import upload_image
from gui.components.segmenter_picker import segmenter_picker
from gui.components.segmentation_display import (
    show_metrics,
    show_model_status,
    show_prediction,
    show_validation_predictions,
)
from gui.components import segmentation_service as svc
from gui.styles import page_header, step_label

page_header(
    "🧩",
    "Multi-Class Segmentation",
    "Label every pixel of an image as bird, cat, dog, or background. "
    "Upload an image to segment it, or review how the model did on the validation set.",
)

segmenter_picker()

if "segmentation_result" not in st.session_state:
    st.session_state.segmentation_result = None
    st.session_state.segmentation_image_id = None

tab_predict, tab_metrics, tab_val = st.tabs(
    ["Predict", "Metrics", "Validation predictions"]
)

with tab_predict:
    left, right = st.columns(2, gap="medium")

    with left:
        with st.container(border=True):
            step_label("1. Upload image")
            image = upload_image("Upload an image to segment")
            model_ready = show_model_status()

            # Fingerprint of the current image, so an old result is not shown for a new upload
            image_id = None if image is None else (image.size, hash(image.tobytes()))

            if image is not None and model_ready:
                if st.button("Run segmentation", type="primary", use_container_width=True):
                    try:
                        with st.spinner("Segmenting..."):
                            st.session_state.segmentation_result = svc.segment_image(image)
                        st.session_state.segmentation_image_id = image_id
                        st.success("Segmentation completed successfully!")
                    except ImportError:
                        st.error("TensorFlow is not installed. Run: pip install tensorflow")
                    except Exception as e:
                        st.error(f"Segmentation failed: {e}")

    with right:
        with st.container(border=True):
            current = (
                st.session_state.segmentation_result
                if image_id is not None
                and st.session_state.segmentation_image_id == image_id
                else None
            )
            show_prediction(current)

with tab_metrics:
    show_metrics()

with tab_val:
    show_validation_predictions()
