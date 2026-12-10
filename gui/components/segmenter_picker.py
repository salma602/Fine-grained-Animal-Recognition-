"""Segmenter picker shared by every page that uses the U-Net segmenter.

    from gui.components.segmenter_picker import segmenter_picker
    segmenter_picker()      # selectbox; the choice is kept for the whole browser session

The choice is stored in st.session_state["segmenter_key"] and applied to src.utils.model_paths
at the start of every run (app.py calls apply_segmenter_choice()), so segmentation,
bird recognition, cat/dog recognition, the individual test and the integrated test all use
the model that is selected here.
"""
import os

import streamlit as st

from src.utils.config import PROJECT_ROOT, load_config
from src.utils.model_paths import (
    default_segmenter_key, segmenter_label, segmenter_options, segmenter_path,
    set_active_segmenter,
)

STATE_KEY = "segmenter_key"      # the choice (source of truth)
WIDGET_KEY = "segmenter_picker"  # the selectbox (only one page is shown at a time)


def apply_segmenter_choice():
    """Make the session's choice the active segmenter. Call at the start of every run."""
    cfg = load_config()
    key = st.session_state.get(STATE_KEY)
    if key not in segmenter_options(cfg):
        key = default_segmenter_key(cfg)
        st.session_state[STATE_KEY] = key
    set_active_segmenter(key)
    return key


def _on_change():
    st.session_state[STATE_KEY] = st.session_state[WIDGET_KEY]
    set_active_segmenter(st.session_state[STATE_KEY])


def segmenter_picker(label="Segmentation model", help_text=None):
    """Render the selectbox and return the selected key."""
    cfg = load_config()
    options = segmenter_options(cfg)
    current = apply_segmenter_choice()

    def _name(key):
        missing = not os.path.exists(segmenter_path(cfg, key))
        return options[key]["label"] + ("  (file not found)" if missing else "")

    if len(options) == 1:     # nothing to choose from
        st.caption(f"Segmentation model: **{options[current]['label']}**")
        return current

    st.session_state[WIDGET_KEY] = current    # keeps the widget in sync with the shared choice
    st.selectbox(
        label,
        list(options),
        format_func=_name,
        key=WIDGET_KEY,
        on_change=_on_change,
        help=help_text or "Used by every step of this page that segments an image. "
                          "The choice is shared with the other pages.",
    )
    path = segmenter_path(cfg, current)
    if not os.path.exists(path):
        st.warning(f"Model file not found: {os.path.relpath(path, PROJECT_ROOT)}")
    return current


def active_label():
    return segmenter_label()
