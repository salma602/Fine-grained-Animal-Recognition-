import streamlit as st

from gui.components.image_upload import upload_image
from gui.components.detection_display import (
    show_metrics,
    show_model_status,
    show_prediction,
    show_validation_predictions,
)
from gui.components import detection_service as svc
from gui.styles import page_header, step_label

page_header(
    "🎯",
    "Bird Detection",
    "Locate the bird in an image and crop it. Upload an image to detect the bird, "
    "or review how the model did on the validation set.",
)

if "detection_result" not in st.session_state:
    st.session_state.detection_result = None
    st.session_state.detection_image_id = None

tab_predict, tab_metrics, tab_val = st.tabs(
    ["Predict", "Metrics", "Validation predictions"]
)

with tab_predict:
    left, right = st.columns(2, gap="medium")

    with left:
        with st.container(border=True):
            step_label("1. Upload image")
            image = upload_image("Upload a bird image to detect")
            model_ready = show_model_status()

            # Fingerprint of the current image, so an old result is not shown for a new upload
            image_id = None if image is None else (image.size, hash(image.tobytes()))

            if image is not None and model_ready:
                if st.button("Run detection", type="primary", use_container_width=True):
                    try:
                        with st.spinner("Detecting..."):
                            st.session_state.detection_result = svc.detect_bird(image)
                        st.session_state.detection_image_id = image_id
                        st.success("Detection completed successfully!")
                    except ImportError:
                        st.error("Ultralytics is not installed. Run: pip install ultralytics")
                    except Exception as e:
                        st.error(f"Detection failed: {e}")

    with right:
        with st.container(border=True):
            current = (
                st.session_state.detection_result
                if image_id is not None
                and st.session_state.detection_image_id == image_id
                else None
            )
            show_prediction(current)

with tab_metrics:
    show_metrics()

with tab_val:
    show_validation_predictions()
