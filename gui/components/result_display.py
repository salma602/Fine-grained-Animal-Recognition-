import streamlit as st


def show_pending_status(message="Run the analysis to see results here."):
    st.markdown(
        '<div class="pending">'
        '<div class="pending-title">No results yet</div>'
        f'<div class="pending-text">{message}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def _title(text):
    st.markdown(f'<div class="step-label">{text}</div>', unsafe_allow_html=True)


def _confidence_block(label, value):
    """Metric, plus a progress bar when the value is numeric (0-1 or 0-100)."""
    if isinstance(value, (int, float)):
        pct = value * 100 if value <= 1 else value
        st.metric(label, f"{pct:.1f}%")
        st.progress(min(max(pct / 100, 0.0), 1.0))
    else:
        st.metric(label, value if value is not None else "N/A")


def show_classification_result(result=None):
    _title("Classification result")
    if result is None:
        show_pending_status()
        return
    st.metric("Animal class", result.get("class", "Unknown"))
    _confidence_block("Confidence", result.get("confidence"))


def show_recognition_result(result=None):
    _title("Recognition result")
    if result is None:
        show_pending_status()
        return
    st.metric("Predicted subclass", result.get("subclass", "Unknown"))
    _confidence_block("Similarity", result.get("similarity"))


def show_segmentation_result(mask=None):
    _title("Segmentation result")
    if mask is None:
        show_pending_status("The segmentation mask will appear here.")
        return
    st.image(mask, caption="Segmentation mask", use_container_width=True)


def show_detection_result(detections=None):
    _title("Detection result")
    if detections is None:
        show_pending_status("Detected bird regions will appear here.")
        return
    st.write(detections)
