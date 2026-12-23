import streamlit as st

from gui.components.image_upload import upload_image
from gui.components.segmenter_picker import segmenter_picker
from gui.components.result_display import show_recognition_result
from gui.components import cat_dog_recognition_service as svc
from gui.styles import page_header, step_label

page_header(
    "🐱", "Cat / Dog Recognition",
    "Find the specific breed of a cat or dog, from the original photo "
    "or from a version with the background removed.",
)

if "cat_dog_result" not in st.session_state:
    st.session_state.cat_dog_result = None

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
        segmented = input_type == "Segmented image"
        st.caption("ResNet-50 · " + ("segmented input · 93.2%" if segmented else "original input · 92.5%")
                   + " validation accuracy")

        if segmented:
            segmenter_picker()

        st.write("")
        step_label("2. Upload image")
        image = upload_image("Upload a cat or dog image")

        if image is not None:
            if st.button("Run recognition", type="primary", use_container_width=True):
                try:
                    with st.spinner("Recognizing the breed..."):
                        res = svc.recognize_cat_dog(image, segmented)
                    res["segmented_mode"] = segmented
                    st.session_state.cat_dog_result = res
                    st.success("Recognition completed successfully!")
                except FileNotFoundError as e:
                    st.error(f"Missing model file(s): {e}")
                except ImportError as e:
                    st.error(f"A required package is missing: {e}. Run: pip install torch torchvision")
                except Exception as e:
                    st.error(f"Recognition failed: {e}")

# only show a result that belongs to the selected input type
result = st.session_state.cat_dog_result
if result is not None and result.get("segmented_mode") != segmented:
    result = None

with right:
    if segmented:
        with st.container(border=True):
            step_label("Segmentation result")
            if result is None:
                st.caption("The segmented animal will appear here.")
            else:
                c1, c2 = st.columns(2)
                c1.image(result["mask_color"], caption="Segmentation mask", use_container_width=True)
                c2.image(result["segmented"], caption="Segmented animal", use_container_width=True)

    with st.container(border=True):
        show_recognition_result(result)
        if result is not None:
            st.caption(f"Detected animal: **{result['animal']}**")
            with st.expander("Top 5 breeds"):
                for name, p in result["top_k"]:
                    st.progress(min(max(p, 0.0), 1.0), text=f"{name} — {p:.1%}")
