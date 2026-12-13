
import streamlit as st

from gui.components import individual_test_service as new_svc
from gui.components import original_individual_test_service as old_svc
from gui.components.segmenter_picker import segmenter_picker
from gui.styles import page_header, step_label


page_header(
    "🔍",
    "Individual Bird Test",
    "Compare reference birds with candidate images."
)


# --------------------------------------------------
# Choose testing method
# --------------------------------------------------

step_label("Choose testing method")

test_method = st.radio(
    "Testing approach",
    [
        "Original - Segmentation + ProtoNet",
        "New - YOLO + from-scratch CNN + ProtoNet"
    ],
    horizontal=False,
    key="individual_test_method"
)

if test_method.startswith("Original"):
    st.info(
        "Uses the original segmentation-based bird matching "
        "pipeline with cosine similarity."
    )
    segmenter_picker()
else:
    st.info(
        "Uses YOLO for bird detection, followed by a CNN trained "
        "from scratch on the detected bird crops (no pretrained weights)."
    )


st.divider()


# --------------------------------------------------
# Upload images
# --------------------------------------------------

left, right = st.columns(2, gap="medium")

with left:

    with st.container(border=True):

        step_label("1. Reference folder")

        references_upload = st.file_uploader(
            "Select reference images",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="individual_references"
        )

        if references_upload:
            st.write(
                f"Selected references: {len(references_upload)}"
            )

            cols = st.columns(3)

            for i, img in enumerate(references_upload):
                with cols[i % 3]:
                    st.image(
                        img,
                        caption=img.name,
                        width=130
                    )


with right:

    with st.container(border=True):

        step_label("2. Candidate images")

        queries = st.file_uploader(
            "Candidate images",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="individual_candidates"
        )

        if queries:
            st.write(
                f"Selected candidates: {len(queries)}"
            )

            cols = st.columns(3)

            for i, img in enumerate(queries):
                with cols[i % 3]:
                    st.image(
                        img,
                        caption=img.name,
                        width=130
                    )


st.divider()


# --------------------------------------------------
# Run selected method
# --------------------------------------------------

if st.button("Run Individual Test", type="primary"):

    if not references_upload:
        st.error("Upload at least one reference image.")

    elif not queries:
        st.error("Upload candidate images first.")

    else:

        references = [
            (img.name, img.getvalue())
            for img in references_upload
        ]

        candidates = [
            (img.name, img.getvalue())
            for img in queries
        ]

        try:

            # ------------------------------------------
            # Original method
            # ------------------------------------------

            if test_method.startswith("Original"):

                with st.spinner(
                    "Running original matching pipeline..."
                ):

                    all_outputs = old_svc.compare_images(
                        references,
                        candidates
                    )

                st.success("Original comparisons completed!")

                for index, output in enumerate(all_outputs, start=1):

                    with st.expander(
                        f"Reference {index}: "
                        f"{output['anchor']['name']}",
                        expanded=True
                    ):

                        st.subheader("Reference bird")

                        st.image(
                            output["anchor"]["segmented"],
                            caption="Segmented reference bird",
                            width=250
                        )

                        st.write(
                            f"Bird coverage: "
                            f"{output['anchor']['bird_share'] * 100:.2f}%"
                        )

                        st.subheader("Comparison results")

                        st.caption(
                            f"Cosine similarity threshold: "
                            f"{output['threshold']:.4f}"
                        )

                        if output["best_match"]:
                            st.success(
                                f"Best match: {output['best_match']}"
                            )
                        else:
                            st.warning("No matching bird found.")

                        for rank, item in enumerate(
                            output["results"], start=1
                        ):

                            with st.container(border=True):

                                col1, col2 = st.columns([1, 2])

                                with col1:
                                    st.image(
                                        item["segmented"],
                                        caption="Segmented bird",
                                        width=180
                                    )

                                with col2:

                                    st.markdown(
                                        f"**Rank {rank}: {item['name']}**"
                                    )

                                    st.write(
                                        f"Similarity: "
                                        f"{item['similarity']:.4f}"
                                    )

                                    st.write(
                                        f"Bird coverage: "
                                        f"{item['bird_share'] * 100:.2f}%"
                                    )

                                    if item["is_match"]:
                                        st.success(item["status"])
                                    else:
                                        st.warning(item["status"])


            # ------------------------------------------
            # New method
            # ------------------------------------------

            else:

                with st.spinner(
                    "Running YOLO-based matching pipeline..."
                ):

                    all_outputs = new_svc.compare_images(
                        references,
                        candidates
                    )

                st.success("New comparisons completed!")

                for index, output in enumerate(all_outputs, start=1):

                    with st.expander(
                        f"Reference {index}: "
                        f"{output['anchor']['name']}",
                        expanded=True
                    ):

                        st.subheader("Reference bird")

                        st.image(
                            output["anchor"]["crop"],
                            caption="Detected reference bird",
                            width=250
                        )

                        st.subheader("Comparison results")

                        st.caption(
                            f"Distance threshold: {output['threshold']}"
                        )

                        if output["best_match"]:
                            st.success(
                                f"Best match: {output['best_match']}"
                            )
                        else:
                            st.warning("No matching bird found.")

                        for rank, item in enumerate(
                            output["results"], start=1
                        ):

                            with st.container(border=True):

                                col1, col2 = st.columns([1, 2])

                                with col1:
                                    st.image(
                                        item["crop"],
                                        caption="Detected bird",
                                        width=180
                                    )

                                with col2:

                                    st.markdown(
                                        f"**Rank {rank}: {item['name']}**"
                                    )

                                    st.write(
                                        f"Distance: {item['distance']:.3f}"
                                    )

                                    if item["is_match"]:
                                        st.success("Potential Match")
                                    else:
                                        st.warning("No Match")

        except Exception as e:
            st.error(
                f"Individual test failed: {e}"
            )
