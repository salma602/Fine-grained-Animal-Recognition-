"""Streamlit widgets for the Bird Detection page (display only, no training)."""
import os

import streamlit as st

from gui.components.result_display import show_pending_status
from gui.components import detection_service as svc
from gui.styles import step_label


def _pct(value):
    return "N/A" if value is None else f"{value * 100:.1f}%"


def _num(value):
    return "N/A" if value is None else f"{value:.3f}"


# Predict tab

def show_model_status():
    """Small notice when the model file is missing. Returns True if the model can be used."""
    if svc.model_available():
        return True
    rel = os.path.relpath(svc.model_path(), svc.PROJECT_ROOT)
    show_pending_status(
        f"Detection model not found at {rel}. Place the trained detector there "
        "(it is created by python -m src.detection.train)."
    )
    return False


def show_prediction(result):
    step_label("Detection result")
    if result is None:
        show_pending_status("The detected bird will appear here.")
        return

    c1, c2 = st.columns(2)
    c1.metric("Bird found", "Yes" if result["found"] else "No")
    c2.metric("Box area", _pct(result["box_share"]))

    if not result["found"]:
        st.info("No bird was detected above the confidence threshold. "
                "The full image is used as the crop.")

    tab_box, tab_crop = st.tabs(["Detection", "Cropped bird"])
    with tab_box:
        st.image(result["vis"], use_container_width=True)
        if result["box"] is not None:
            x1, y1, x2, y2 = result["box"]
            st.caption(f"Box (x1, y1, x2, y2): {x1}, {y1}, {x2}, {y2}")
    with tab_crop:
        st.image(result["crop"], use_container_width=True)

    st.write("")
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download detection (PNG)",
        svc.encode_png(result["vis"]),
        file_name="detection.png",
        mime="image/png",
        use_container_width=True,
    )
    d2.download_button(
        "Download crop (PNG)",
        svc.encode_png(result["crop"]),
        file_name="cropped_bird.png",
        mime="image/png",
        use_container_width=True,
    )


# Metrics tab

PLOTS = [
    ("Training curves", "results.png"),
    ("Precision-Recall curve", "BoxPR_curve.png"),
    ("F1 curve", "BoxF1_curve.png"),
    ("Normalized confusion matrix", "confusion_matrix_normalized.png"),
]


def show_metrics():
    results = svc.load_results()
    plots = [(title, svc.find_artifact(name)) for title, name in PLOTS]
    plots = [(title, path) for title, path in plots if path is not None]

    if results is None and not plots:
        show_pending_status(
            "No metrics found. Expected partC_results.json and the training plots in "
            "outputs/detection/."
        )
        return

    if results is not None:
        val = results.get("validation", {})
        step_label("Validation metrics", "Computed on the held-out validation images.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precision", _num(val.get("precision")))
        c2.metric("Recall", _num(val.get("recall")))
        c3.metric("mAP50", _num(val.get("mAP50")))
        c4.metric("mAP50-95", _num(val.get("mAP50_95")))

        split = results.get("split", {})
        info = []
        if split:
            info.append(("Train images", split.get("train_samples")))
            info.append(("Validation images", split.get("val_samples")))
        if results.get("epochs_run") is not None:
            info.append(("Epochs run", results["epochs_run"]))
        if results.get("train_time_min") is not None:
            info.append(("Training time", f"{results['train_time_min']:.1f} min"))
        if results.get("val_inference_time_per_image_s") is not None:
            info.append(("Inference / image",
                         f"{results['val_inference_time_per_image_s'] * 1000:.1f} ms"))
        if info:
            st.write("")
            step_label("Training setup")
            cols = st.columns(len(info))
            for col, (label, value) in zip(cols, info):
                col.metric(label, value)

    if plots:
        st.write("")
        step_label("Training curves and evaluation plots")
        for i in range(0, len(plots), 2):
            cols = st.columns(2, gap="medium")
            for col, (title, path) in zip(cols, plots[i:i + 2]):
                with col:
                    with st.container(border=True):
                        st.image(path, caption=title, use_container_width=True)


# Validation predictions tab

def show_validation_predictions():
    pairs = svc.val_prediction_files()
    if not pairs:
        show_pending_status(
            "No validation predictions found. Expected val_batch*_pred.jpg in outputs/detection/."
        )
        return

    step_label("Sample predictions", "Detection results on batches of validation images.")
    for pred, labels in pairs:
        with st.container(border=True):
            if labels is None:
                st.image(pred, caption="Predictions", use_container_width=True)
            else:
                c1, c2 = st.columns(2)
                c1.image(labels, caption="Ground truth", use_container_width=True)
                c2.image(pred, caption="Predictions", use_container_width=True)
