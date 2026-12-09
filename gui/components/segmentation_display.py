"""Streamlit widgets for the Segmentation page (display only, no training)."""
import os

import pandas as pd
import streamlit as st

from gui.components.result_display import show_pending_status
from gui.components import segmentation_service as svc
from gui.styles import step_label
from src.segmentation.dataset import CLASS_NAMES
from src.utils.config import load_config

PAGE_SIZE = 4


def show_legend():
    chips = ['<span style="display:inline-flex;align-items:center;margin-right:1rem;font-size:.85rem">'
             '<span style="width:10px;height:10px;border-radius:3px;margin-right:.35rem;'
             'background:#000;border:1px solid var(--line)"></span>Background</span>']
    for name, (r, g, b) in svc.CLASS_COLORS_RGB.items():
        chips.append(
            '<span style="display:inline-flex;align-items:center;margin-right:1rem;font-size:.85rem">'
            f'<span style="width:10px;height:10px;border-radius:3px;margin-right:.35rem;'
            f'background:rgb({r},{g},{b})"></span>{name.capitalize()}</span>'
        )
    st.markdown("".join(chips), unsafe_allow_html=True)


def _rel(path):
    return os.path.relpath(path, svc.PROJECT_ROOT).replace(os.sep, "/")


def _pct(value):
    return "N/A" if value is None else f"{value * 100:.1f}%"


def _num(value):
    return "N/A" if value is None else f"{value:.3f}"


# ------------------------------------------------------------------
# Predict tab
# ------------------------------------------------------------------

def show_prediction(result):
    step_label("Segmentation result")
    if result is None:
        show_pending_status("The predicted mask will appear here.")
        return

    animal = result["animal"]
    c1, c2 = st.columns(2)
    c1.metric("Detected animal", animal.capitalize() if animal else "None found")
    c2.metric("Animal coverage", _pct(1 - result["shares"]["background"]))

    tab_overlay, tab_mask, tab_cutout = st.tabs(["Overlay", "Mask", "Cutout"])
    with tab_overlay:
        st.image(result["overlay"], use_container_width=True)
    with tab_mask:
        st.image(result["mask_color"], use_container_width=True)
    with tab_cutout:
        st.image(result["segmented"], use_container_width=True)
    show_legend()

    st.write("")
    step_label("Pixel share by class")
    for name in CLASS_NAMES:
        share = result["shares"][name]
        st.write(f"**{name}:** {share * 100:.2f}%")
        st.progress(min(max(float(share), 0.0), 1.0))

    st.write("")
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download mask (PNG)",
        svc.encode_png(result["mask"]),
        file_name="predicted_mask.png",
        mime="image/png",
        use_container_width=True,
        help="Label map: 0 background, 1 bird, 2 cat, 3 dog",
    )
    d2.download_button(
        "Download cutout (PNG)",
        svc.encode_png(result["segmented"], rgb=True),
        file_name="segmented_image.png",
        mime="image/png",
        use_container_width=True,
    )


def show_model_status():
    """Small notice when the model file is missing. Returns True if the model can be used."""
    if svc.model_available():
        return True
    rel = os.path.relpath(svc.model_path(), svc.PROJECT_ROOT)
    show_pending_status(
        f"Segmentation model not found at {rel}. Place the trained model there "
        "(it is created by python -m src.segmentation.train)."
    )
    return False


# ------------------------------------------------------------------
# Metrics tab
# ------------------------------------------------------------------

def show_metrics():
    results = svc.load_results()
    metrics_plot = svc.find_artifact(svc.METRICS_PLOT)

    st.caption(f"Results for: **{svc.model_label()}**")
    if results is None and metrics_plot is None:
        show_pending_status(
            "No metrics found for this model. Expected partB_results.json and partB_metrics.png in "
            f"{_rel(svc.results_dir())}/."
        )
        return

    if results is not None:
        val = results.get("validation", {})
        step_label("Validation metrics", "Computed on the held-out validation images.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pixel accuracy", _pct(val.get("pixel_accuracy")))
        c2.metric("Mean IoU", _num(val.get("mean_iou")))
        c3.metric("Mean Dice", _num(val.get("mean_dice")))
        c4.metric("Animal mean IoU", _num(val.get("foreground_mean_iou")))

        per_class = val.get("per_class", {})
        if per_class:
            df = pd.DataFrame(
                {
                    "Class": [n.capitalize() for n in per_class],
                    "IoU": [m.get("iou") for m in per_class.values()],
                    "Dice": [m.get("dice") for m in per_class.values()],
                    "Pixels": [m.get("true_pixels") for m in per_class.values()],
                }
            )
            st.write("")
            left, right = st.columns([1, 1], gap="medium")
            with left:
                with st.container(border=True):
                    step_label("Per-class scores")
                    st.dataframe(
                        df,
                        hide_index=True,
                        use_container_width=True,
                        column_config={
                            "IoU": st.column_config.NumberColumn(format="%.3f"),
                            "Dice": st.column_config.NumberColumn(format="%.3f"),
                            "Pixels": st.column_config.NumberColumn(format="%d"),
                        },
                    )
            with right:
                with st.container(border=True):
                    step_label("IoU and Dice")
                    chart = df.set_index("Class")[["IoU", "Dice"]]
                    try:
                        st.bar_chart(chart, stack=False, height=220)
                    except TypeError:  # older Streamlit without the stack option
                        st.bar_chart(chart, height=220)

        split = results.get("split", {})
        info = []
        if split:
            info.append(("Train images", split.get("train_samples")))
            info.append(("Validation images", split.get("val_samples")))
        if results.get("epochs_run") is not None:
            info.append(("Epochs run", results["epochs_run"]))
        if results.get("val_inference_time_per_image_s") is not None:
            info.append(("Inference / image", f"{results['val_inference_time_per_image_s'] * 1000:.0f} ms"))
        if info:
            st.write("")
            step_label("Training setup")
            cols = st.columns(len(info))
            for col, (label, value) in zip(cols, info):
                col.metric(label, value)

    if metrics_plot is not None:
        st.write("")
        step_label("Training curves and per-class metrics")
        with st.container(border=True):
            st.image(metrics_plot, use_container_width=True)


# ------------------------------------------------------------------
# Validation predictions tab
# ------------------------------------------------------------------

def show_validation_predictions():
    plot = svc.find_artifact(svc.VAL_PLOT)
    masks_dir = svc.val_masks_dir()

    st.caption(f"Results for: **{svc.model_label()}**")
    if plot is None and masks_dir is None:
        show_pending_status(
            "No validation predictions found for this model. Expected partB_val_predictions.png and "
            f"val_predicted_masks/ in {_rel(svc.results_dir())}/."
        )
        return

    if plot is not None:
        step_label("Sample predictions", "Image, ground truth and prediction for random validation images.")
        with st.container(border=True):
            st.image(plot, use_container_width=True)

    if masks_dir is None:
        return

    st.write("")
    step_label("Browse validation masks")
    dataset_dir = load_config()["dataset_dir"]
    samples = svc.cached_val_samples(masks_dir, dataset_dir, svc.val_masks_token(masks_dir))
    if not samples:
        show_pending_status("The validation mask folder is empty.")
        return

    has_gt = any(s["iou"] is not None for s in samples)
    if not has_gt:
        st.markdown(
            '<div class="step-hint">The original dataset (Data/) was not found, '
            'so only the predicted masks are shown.</div>',
            unsafe_allow_html=True,
        )

    f1, f2 = st.columns(2)
    animal = f1.selectbox("Predicted animal", ["All"] + [n.capitalize() for n in CLASS_NAMES[1:]])
    if has_gt:
        order = f2.selectbox("Sort by", ["File name", "Lowest IoU first", "Highest IoU first"])
    else:
        order = "File name"

    shown = [s for s in samples if animal == "All" or s["pred_animal"] == animal.lower()]
    if order != "File name":
        known = sorted((s for s in shown if s["iou"] is not None), key=lambda s: s["iou"],
                       reverse=(order == "Highest IoU first"))
        shown = known + [s for s in shown if s["iou"] is None]

    if not shown:
        show_pending_status("No validation image matches this filter.")
        return

    pages = max(1, -(-len(shown) // PAGE_SIZE))
    # a filter change can leave the stored page out of range
    if st.session_state.get("seg_val_page", 1) > pages:
        st.session_state["seg_val_page"] = 1
    page = st.number_input(
        f"Page (1-{pages}) · {len(shown)} images", 1, pages, 1, key="seg_val_page"
    ) if pages > 1 else 1

    start = (page - 1) * PAGE_SIZE
    for sample in shown[start:start + PAGE_SIZE]:
        image, gt, pred = svc.load_val_triplet(sample)
        with st.container(border=True):
            caption = f"**{sample['name']}** · predicted {sample['pred_animal']}"
            if sample["iou"] is not None:
                caption += f" · animal IoU {sample['iou']:.3f}"
                if sample["true_animal"] != sample["pred_animal"]:
                    caption += f" · true class {sample['true_animal']}"
            st.markdown(caption)
            if image is None:
                st.image(pred, caption="Predicted mask", width=240)
            else:
                c1, c2, c3 = st.columns(3)
                c1.image(image, caption="Image", use_container_width=True)
                c2.image(gt, caption="Ground truth", use_container_width=True)
                c3.image(pred, caption="Prediction", use_container_width=True)
    show_legend()
