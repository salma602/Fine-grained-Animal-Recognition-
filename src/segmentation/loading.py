"""Load a trained segmenter (.keras) for inference.

Models trained in Colab can be saved by a newer Keras than the one installed on the machine
that runs the GUI. The usual symptom is an "unrecognized keyword arguments: quantization_config"
error. In that case the config inside the archive is cleaned and the model is loaded from a
temporary copy; nothing on disk is changed.
"""
import json
import os
import tempfile
import zipfile


def _strip_quantization_config(obj):
    if isinstance(obj, dict):
        obj.pop("quantization_config", None)
        for value in obj.values():
            _strip_quantization_config(value)
    elif isinstance(obj, list):
        for item in obj:
            _strip_quantization_config(item)


def load_segmenter_model(path):
    import tensorflow as tf

    try:
        return tf.keras.models.load_model(path, compile=False)   # inference only
    except (TypeError, ValueError) as error:
        if "quantization_config" not in str(error):
            raise

    fd, tmp_path = tempfile.mkstemp(suffix=".keras")
    os.close(fd)
    try:
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(tmp_path, "w") as target:
            for item in source.infolist():
                data = source.read(item.filename)
                if item.filename == "config.json":
                    config = json.loads(data.decode("utf-8"))
                    _strip_quantization_config(config)
                    data = json.dumps(config).encode("utf-8")
                target.writestr(item, data)
        return tf.keras.models.load_model(tmp_path, compile=False)
    finally:
        os.remove(tmp_path)
