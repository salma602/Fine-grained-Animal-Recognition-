"""Integrated Test page: a thin Streamlit wrapper around src/pipeline/runner.py.

The logic (classify -> segmentation / detection -> subclass, and the output
files) is in the runner and is shared with scripts/integrated_test.py. This
file only caches the models, saves the uploads to a temporary folder, and
reads the result files back for display.

    results = run_uploads([("a.jpg", bytes), ...], cat_dog_input="segmented")
    results["items"][i]   # {"name", "lines", "detection" (RGB or None), "segmentation" (RGB), "error"}
    results["zip"]        # bytes: every output file (txt + images), as the script writes them
"""
import io
import os
import tempfile
import zipfile

import cv2
import streamlit as st

from src.pipeline import runner
from src.utils.config import load_config


@st.cache_resource(show_spinner="Loading all models...")
def get_pipeline():
    return runner.build_pipeline(load_config())


def unavailable_warnings(pipeline):
    """Reasons for recognisers whose model file is missing (their output is 'unknown')."""
    recognizers = list(pipeline.bird_recognizers.values()) + [pipeline.cat_dog_recognizer]
    return [r.reason for r in recognizers if hasattr(r, "reason")]


def _read_rgb(path):
    if not os.path.exists(path):
        return None
    image = cv2.imread(path)
    return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _unique_names(names):
    seen, out = {}, []
    for name in names:
        stem, ext = os.path.splitext(name)
        n = seen.get(name, 0)
        seen[name] = n + 1
        out.append(name if n == 0 else f"{stem}_{n}{ext}")
    return out


def run_uploads(files, cat_dog_input="segmented", pipeline=None):
    """files: list of (name, bytes). Never raises for a single bad image."""
    pipeline = pipeline or get_pipeline()
    items = []

    with tempfile.TemporaryDirectory() as tmp:
        in_dir, out_dir = os.path.join(tmp, "in"), os.path.join(tmp, "out")
        os.makedirs(in_dir)

        for name, data in zip(_unique_names([n for n, _ in files]), [d for _, d in files]):
            path = os.path.join(in_dir, name)
            with open(path, "wb") as f:
                f.write(data)

            stem = os.path.splitext(name)[0]
            item = {"name": name, "lines": None, "detection": None, "segmentation": None, "error": None}
            try:
                item["lines"] = runner.process_image(pipeline, path, out_dir, cat_dog_input)
                item["detection"] = _read_rgb(os.path.join(out_dir, stem + "_detection.png"))
                item["segmentation"] = _read_rgb(os.path.join(out_dir, stem + "_segmentation.png"))
            except Exception as error:
                item["error"] = str(error)
            items.append(item)

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            if os.path.isdir(out_dir):
                for file_name in sorted(os.listdir(out_dir)):
                    archive.write(os.path.join(out_dir, file_name), file_name)

    return {"items": items, "zip": buffer.getvalue()}
