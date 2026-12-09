import streamlit as st

from gui.components import integrated_service as svc
from gui.components.segmenter_picker import segmenter_picker
from gui.components.evaluation_panel import show_evaluation_panel
from gui.styles import page_header, step_label

page_header(
    "🧪",
    "Integrated Test",
    "Run the full pipeline on one or more images: classification, segmentation, "
    "bird detection and subclass recognition.",
)

segmenter_picker()   # used for the segmentation mask and the cat / dog / bird recognition inputs

if "integrated_output" not in st.session_state:
    st.session_state.integrated_output = None

with st.container(border=True):
    step_label("1. Upload images", "Birds, cats and dogs can be mixed. Each image is routed automatically.")
    files = st.file_uploader(
        "Images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="integrated_files",
        label_visibility="collapsed",
    )

    if st.button("Run integrated test", type="primary", use_container_width=True):
        if not files:
            st.error("Upload at least one image.")
        else:
            try:
                pipeline = svc.get_pipeline()
                with st.spinner(f"Processing {len(files)} image(s)..."):
                    st.session_state.integrated_output = svc.run_uploads(
                        [(f.name, f.getvalue()) for f in files], "both", pipeline
                    )
                st.session_state.integrated_warnings = svc.unavailable_warnings(pipeline)
            except ImportError as e:
                st.error(f"A required package is missing: {e}")
            except Exception as e:
                st.error(f"Could not run the pipeline: {e}")

output = st.session_state.integrated_output

if output is not None:
    for reason in st.session_state.get("integrated_warnings", []):
        st.warning(reason)

    st.download_button(
        "Download all outputs (.zip)",
        data=output["zip"],
        file_name="integrated_test_outputs.zip",
        mime="application/zip",
    )

    show_evaluation_panel(output)

    for item in output["items"]:
        with st.container(border=True):
            st.markdown(f"**{item['name']}**")
            if item["error"]:
                st.error(f"Failed: {item['error']}")
                continue

            lines = item["lines"]
            info, *images = st.columns(3 if item["detection"] is not None else 2)
            with info:
                st.metric("Animal", lines[0])
                if lines[0] != "bird" and "," in lines[1]:   # cat / dog: "<original>,<segmented>"
                    from_original, from_segmented = lines[1].split(",", 1)
                    st.metric("Subclass (original image)", from_original)
                    st.metric("Subclass (segmented image)", from_segmented)
                else:
                    st.metric("Subclass", lines[1])
                if len(lines) > 2:
                    st.caption(f"Subclass from the segmented bird: **{lines[2]}**")
                    st.caption("(first value above: from the detected bird)")
            shown = [("Segmentation mask", item["segmentation"])]
            if item["detection"] is not None:
                shown.insert(0, ("Detection", item["detection"]))
            for col, (caption, image) in zip(images, shown):
                col.image(image, caption=caption, use_container_width=True)