
import streamlit as st

from gui.components import bird_fewshot_service as svc
from gui.components.bird_fewshot_display import show_fewshot_results
from gui.styles import (
    page_header,
    step_label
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


# Keep the latest result across reruns (Streamlit reruns the whole page on every click)
if "fewshot_output" not in st.session_state:
    st.session_state.fewshot_output = None
    st.session_state.fewshot_inputs_id = None


def _uploads_id(anchor_file, query_files):
    """Fingerprint of the current uploads, so an old result is never shown for new images."""
    if anchor_file is None or not query_files:
        return None
    return (
        (anchor_file.name, hash(anchor_file.getvalue())),
        tuple((f.name, hash(f.getvalue())) for f in query_files),
    )


current_id = _uploads_id(anchor, queries)


if st.button(
    "Run individual test",
    type="primary"
):

    if anchor is None:

        st.error("Upload a reference image to continue.")

    elif not queries:

        st.error("Upload at least one image to compare.")

    else:

        try:
            with st.spinner("Comparing images..."):
                st.session_state.fewshot_output = svc.compare_images(
                    (anchor.name, anchor.getvalue()),
                    [(f.name, f.getvalue()) for f in queries],
                )
            st.session_state.fewshot_inputs_id = current_id
            st.success("Comparison completed successfully!")
        except ImportError:
            st.error("TensorFlow is not installed. Run: pip install tensorflow")
        except Exception as e:
            st.error(f"Comparison failed: {e}")


# Show the stored result only if it belongs to the images currently uploaded
output = (
    st.session_state.fewshot_output
    if current_id is not None
    and st.session_state.fewshot_inputs_id == current_id
    else None
)

with st.container(border=True):

    show_fewshot_results(output)