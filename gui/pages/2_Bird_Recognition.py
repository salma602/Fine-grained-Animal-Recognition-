import streamlit as st

from gui.components.image_upload import upload_image
from gui.components.result_display import (
    show_recognition_result,
    show_detection_result,
    show_segmentation_result,
)
from gui.styles import page_header, step_label, model_not_connected_toast

page_header(
    "🐦", "Bird Recognition",
    "Identify a bird species. Choose whether the bird is first located by detection "
    "or cut out by segmentation.",
)

left, right = st.columns(2, gap="medium")

with left:
    with st.container(border=True):
        step_label("1. Choose method")
        mode = st.radio(
            "Recognition method",
            ["Detection-based", "Segmentation-based"],
            horizontal=True,
            label_visibility="collapsed",
        )

        st.write("")
        step_label("2. Upload image")
        image = upload_image("Upload a bird image")

        if image is not None:
            if st.button("Run bird recognition", type="primary", use_container_width=True):
                model_not_connected_toast("bird recognition models")

with right:
    with st.container(border=True):
        if mode == "Detection-based":
            show_detection_result()
        else:
            show_segmentation_result()

    with st.container(border=True):
        show_recognition_result()
