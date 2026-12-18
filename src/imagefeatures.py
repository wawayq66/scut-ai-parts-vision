"""Frozen-CNN features for the image-level baseline.

Training and inference must agree on every step from "BGR array" to "feature
vector", so the resize, normalisation and backbone all live here.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torchvision import models, transforms

IMG_SIZE = 384
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_backbone(device: str | torch.device = "cpu"):
    """ResNet18 with the classifier removed: 512-d pooled features."""
    backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = torch.nn.Identity()
    backbone.to(device).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    return backbone


@torch.no_grad()
def extract(backbone, images: list[np.ndarray], device="cpu", batch: int = 8) -> np.ndarray:
    tf = build_transform()
    feats = []
    for i in range(0, len(images), batch):
        chunk = []
        for bgr in images[i:i + batch]:
            chunk.append(tf(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        out = backbone(torch.stack(chunk).to(device))
        feats.append(out.cpu().numpy())
    return np.concatenate(feats, axis=0) if feats else np.zeros((0, 512), dtype=np.float32)
