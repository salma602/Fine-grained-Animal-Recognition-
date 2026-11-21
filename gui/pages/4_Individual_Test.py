
import streamlit as st

from gui.components.result_display import show_pending_status
from gui.styles import (
    page_header,
    step_label,
    model_not_connected_toast
)


page_header(
    "🔍",
    "Individual Bird Test",
    "Check whether new bird images match a reference image, "
    "even for categories the model has never seen."
)


left, right = st.columns(2, gap="medium")


with left:

    with st.container(border=True):

        step_label(
            "1. Reference image",
            "The bird you want to compare against."
        )

        anchor = st.file_uploader(
            "Reference image",
            type=["jpg", "jpeg", "png"],
            key="anchor",
            label_visibility="collapsed"
        )

        if anchor is not None:

            st.image(
                anchor,
                caption="Reference image",
                width=260
            )


with right:

    with st.container(border=True):

        step_label(
            "2. Images to compare",
            "You can add several images at once."
        )

        queries = st.file_uploader(
            "Images to compare",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="queries",
            label_visibility="collapsed"
        )

        if queries:

            cols = st.columns(3)

            for i, img in enumerate(queries):

                with cols[i % 3]:

                    st.image(
                        img,
                        caption=f"Image {i + 1}",
                        width=170
                    )


st.divider()


if st.button(
    "Run individual test",
    type="primary"
):

    if anchor is None:

        st.error("Upload a reference image to continue.")

    elif not queries:

        st.error("Upload at least one image to compare.")

    else:

        model_not_connected_toast(
            "few-shot recognition model"
        )


with st.container(border=True):

    step_label("Comparison results")

    show_pending_status(
        "Similarity scores and Match / No match results will appear here."
    )
