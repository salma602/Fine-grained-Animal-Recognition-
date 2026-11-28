import os
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load_config(path=None):
    path = path or os.path.join(PROJECT_ROOT, "config", "config.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # make paths absolute (relative to the project root)
    for key in ("dataset_dir", "models_dir"):
        if not os.path.isabs(cfg[key]):
            cfg[key] = os.path.join(PROJECT_ROOT, cfg[key])
    return cfg