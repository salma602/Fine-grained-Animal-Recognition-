"""Part E core: cat / dog breed recognition (no Streamlit here).

Shared by the standalone GUI page and the integrated pipeline. It follows the same
contract as the other recognisers in fewshot_recognizer.py:

    predict(image_bgr, **kwargs) -> {"subclass": str, "similarity": float, ...}

AnimalPipeline already prepares the image (original, or segmented with a black
background) and passes two optional keyword arguments:

    segmented : True  -> cls_segmented_gt.pth  (ResNet-50, 93.49 % val acc)
                False -> cls_original.pth      (ResNet-50, 94.52 % val acc)
    parent    : "cat" | "dog" from Part A; limits the answer to that animal's breeds

These are the best-accuracy models of the 4 trained in notebooks/team1/PartE_cat_dog_4models.ipynb
(cls_original, cls_segmented_gt, fs_original, fs_segmented_gt). At test time the segmented input
comes from the Part B segmentation model (predicted mask, black background).

Checkpoints live in <models_dir>/cat_dog_recognition/. PyTorch is imported lazily.
"""
import os

import cv2

from src.utils.config import load_config

MODEL_SUBDIR = "cat_dog_recognition"
CKPT = {"original": "cls_original.pth", "segmented": "cls_segmented_gt.pth"}


def model_dir(models_dir=None):
    return os.path.join(models_dir or load_config()["models_dir"], MODEL_SUBDIR)


def model_path(kind, models_dir=None):
    return os.path.join(model_dir(models_dir), CKPT[kind])


def missing_files(models_dir=None, segmented=None):
    """Missing checkpoints. segmented=None checks both models."""
    kinds = ["original", "segmented"] if segmented is None else ["segmented" if segmented else "original"]
    return [p for p in (model_path(k, models_dir) for k in kinds) if not os.path.exists(p)]


class CatDogRecognizer:
    def __init__(self, nets, device):
        self.nets = nets            # {"original"|"segmented": (model, class_names)}
        self.device = device

    @classmethod
    def from_files(cls, models_dir=None):
        import torch
        import torch.nn as nn
        from torchvision import models

        missing = missing_files(models_dir)
        if missing:
            raise FileNotFoundError("Cat/dog recognition file not found: " + "; ".join(missing))

        device = "cuda" if torch.cuda.is_available() else "cpu"
        nets = {}
        for kind in CKPT:
            ck = torch.load(model_path(kind, models_dir), map_location=device, weights_only=False)
            net = models.resnet50()
            net.fc = nn.Linear(2048, len(ck["classes"]))
            net.load_state_dict(ck["state_dict"])
            nets[kind] = (net.to(device).eval(), ck["classes"])   # classes look like "cat/Persian"
        return cls(nets, device)

    def predict(self, image_bgr, parent=None, segmented=True, top_k=5, **kwargs):
        import numpy as np
        import torch
        from PIL import Image
        from torchvision import transforms as T

        net, classes = self.nets["segmented" if segmented else "original"]
        tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            logits = net(tf(pil).unsqueeze(0).to(self.device)).float()[0].cpu()
        parent = parent.lower() if isinstance(parent, str) else None
        if parent in ("cat", "dog"):
            logits[torch.tensor([not c.startswith(parent + "/") for c in classes])] = float("-inf")
        probs = torch.softmax(logits, dim=0)
        conf, idx = probs.topk(min(top_k, len(classes)))
        top = [(classes[i].split("/", 1)[1], float(c)) for c, i in zip(conf, idx)]
        return {
            "subclass": top[0][0],
            "similarity": top[0][1],
            "animal": classes[int(idx[0])].split("/", 1)[0],
            "top_k": top,
        }
