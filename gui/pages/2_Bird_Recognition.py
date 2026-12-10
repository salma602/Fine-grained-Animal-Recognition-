import streamlit as st

from gui.components.image_upload import upload_image
from gui.components.segmenter_picker import segmenter_picker
from gui.components.result_display import show_recognition_result, show_detection_result
from gui.components import bird_recognition_service as svc
from gui.styles import page_header, step_label

page_header(
    "🐦", "Bird Recognition",
    "Identify a bird species. Choose whether the bird is first located by detection "
    "or cut out by segmentation.",
)

if "bird_recognition_result" not in st.session_state:
    st.session_state.bird_recognition_result = None

left, right = st.columns(2, gap="medium")

with left:
    with st.container(border=True):
        step_label("1. Choose method")
        mode = st.radio(
            "Recognition method",
            ["Segmentation-based", "Detection-based"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if mode == "Segmentation-based":
            segmenter_picker()

        st.write("")
        step_label("2. Upload image")
        image = upload_image("Upload a bird image")

        if mode == "Detection-based":
            st.info("The detection-based recognition model is not available yet.")
        elif image is not None:
            if st.button("Run bird recognition", type="primary", use_container_width=True):
                try:
                    with st.spinner("Recognizing the bird..."):
                        st.session_state.bird_recognition_result = svc.recognize_bird(image)
                    st.success("Recognition completed successfully!")
                except FileNotFoundError as e:
                    st.error(f"Missing model file(s): {e}")
                except ImportError:
                    st.error("TensorFlow is not installed. Run: pip install tensorflow")
                except Exception as e:
                    st.error(f"Recognition failed: {e}")

result = st.session_state.bird_recognition_result if mode == "Segmentation-based" else None

with right:
    with st.container(border=True):
        if mode == "Detection-based":
            show_detection_result()
        else:
            step_label("Segmentation result")
            if result is None:
                st.caption("The segmented bird will appear here.")
            else:
                c1, c2 = st.columns(2)
                c1.image(result["mask_color"], caption="Segmentation mask", use_container_width=True)
                c2.image(result["segmented"], caption="Segmented bird", use_container_width=True)

    with st.container(border=True):
        show_recognition_result(result)
