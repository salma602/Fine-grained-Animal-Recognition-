import streamlit as st

from gui.components.image_upload import upload_image
from gui.components.result_display import show_classification_result
from gui.styles import page_header, step_label, model_not_connected_toast

page_header(
    "🐾", "Animal Classification",
    "Upload an image and the system tells you whether it shows a bird, a cat, or a dog.",
)

left, right = st.columns(2, gap="medium")

with left:
    with st.container(border=True):
        step_label("1. Upload image")
        image = upload_image("Upload an animal image")

        if image is not None:
            if st.button("Run classification", type="primary", use_container_width=True):
                model_not_connected_toast("classification model")

with right:
    with st.container(border=True):
        show_classification_result()
