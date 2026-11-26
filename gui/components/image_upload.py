
import streamlit as st
from PIL import Image


def upload_image(label="Upload an image"):
    """
    Upload an image and display a compact preview.

    Returns:
        PIL.Image.Image in RGB format, or None.
    """

    uploaded_file = st.file_uploader(
        label,
        type=["jpg", "jpeg", "png"],
        key=label,
        help="Supported formats: JPG, JPEG, PNG"
    )

    if uploaded_file is None:
        return None

    try:
        image = Image.open(uploaded_file).convert("RGB")

    except Exception:
        st.error("Could not read this image. Please upload a valid image.")
        return None

    st.image(
        image,
        caption=(
            f"{uploaded_file.name} · "
            f"{image.width} × {image.height} px"
        ),
        width=300
    )

    return image
