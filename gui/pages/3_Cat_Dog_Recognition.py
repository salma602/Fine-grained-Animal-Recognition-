import streamlit as st

from gui.components.image_upload import upload_image
from gui.components.result_display import (
    show_recognition_result,
    show_segmentation_result,
)
from gui.styles import page_header, step_label, model_not_connected_toast

page_header(
    "🐱", "Cat / Dog Recognition",
    "Find the specific breed of a cat or dog, from the original photo "
    "or from a version with the background removed.",
)

left, right = st.columns(2, gap="medium")

with left:
    with st.container(border=True):
        step_label("1. Choose input type")
        input_type = st.radio(
            "Input type",
            ["Original image", "Segmented image"],
            horizontal=True,
            label_visibility="collapsed",
        )

        st.write("")
        step_label("2. Upload image")
        image = upload_image("Upload a cat or dog image")

        if image is not None:
            if st.button("Run recognition", type="primary", use_container_width=True):
                model_not_connected_toast("cat / dog recognition model")

with right:
    if input_type == "Segmented image":
        with st.container(border=True):
            show_segmentation_result()

    with st.container(border=True):
        show_recognition_result()
