"""Crop extraction and the classifier that turns a crop into a class.

The crop is cut at **native resolution** and pasted into a fixed canvas instead
of being stretched to fill it. That is not cosmetic: the five classes differ by
size (M4 shank 4 mm vs M5 5 mm, M4x25 vs M4x10), so any resize that fills the
frame erases the only cue that separates them. An earlier version used
``RandomResizedCrop`` and the model confused long_screw with thin_screw 21/46
times -- both are M4, differing only in length.

Everything about the crop lives here so training and inference cannot drift
apart.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


class RandomGamma:
    """Brightness in the exponent rather than by scaling: LED dimming and
    exposure drift move the tone curve, and a linear brightness jitter does not
    imitate that."""

    def __init__(self, lo: float = 0.6, hi: float = 1.7):
        self.lo, self.hi = lo, hi

    def __call__(self, img):
        g = float(np.random.uniform(self.lo, self.hi))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return Image.fromarray(np.clip(arr ** g * 255.0, 0, 255).astype(np.uint8))

# Largest part is the 26 mm long screw at ~6.25 px/mm = 163 px, so a 192 px
# canvas holds everything without scaling anything down.
CANVAS = 192
MARGIN = 0.12
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_canvas(image: np.ndarray, box, canvas: int = CANVAS, margin: float = MARGIN) -> np.ndarray:
    """Cut a square region around `box` at native scale, pasted into a canvas."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = int(np.ceil(max(bw, bh) * (1.0 + 2 * margin)))
    side = max(8, min(side, canvas))

    rx0, ry0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    sx0, sy0 = max(0, rx0), max(0, ry0)
    sx1, sy1 = min(w, rx0 + side), min(h, ry0 + side)
    patch = image[sy0:sy1, sx0:sx1]
    if patch.size == 0:
        return np.zeros((canvas, canvas, 3), dtype=np.uint8)

    # Fill the area outside the frame with the board colour estimated from the
    # patch itself: parts are dark, so a high percentile lands on the board.
    fill = np.percentile(patch.reshape(-1, 3), 80, axis=0)
    out = np.empty((canvas, canvas, 3), dtype=np.uint8)
    out[:, :] = fill.astype(np.uint8)

    ox = (canvas - side) // 2 + (sx0 - rx0)
    oy = (canvas - side) // 2 + (sy0 - ry0)
    out[oy:oy + patch.shape[0], ox:ox + patch.shape[1]] = patch
    return out


def build_transform(train: bool):
    """No resize anywhere: the canvas already carries the size information."""
    if train:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomAffine(degrees=0, translate=(0.12, 0.12),
                                    scale=(0.95, 1.05), fill=0),
            transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.4, hue=0.04),
            RandomGamma(0.6, 1.7),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_model(num_classes: int = 6, pretrained: bool = False):
    from torchvision import models

    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model


def load_crop_model(path: str | Path, device: str | torch.device = "cpu"):
    """Return (model, class_names). The checkpoint carries its own class order."""
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    names = ckpt.get("classes")
    if not names:
        raise RuntimeError(f"{path} has no class list; retrain with train/train_crop.py")
    model = build_model(len(names))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, list(names)


@torch.no_grad()
def classify_crops(model, image: np.ndarray, boxes, device="cpu", batch: int = 32):
    """Classify each box in `image`; returns (class_id, score) per box."""
    if not boxes:
        return []
    tf = build_transform(train=False)
    tensors = []
    for box in boxes:
        crop = crop_canvas(image, box)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensors.append(tf(rgb))
    out: list[tuple[int, float]] = []
    for i in range(0, len(tensors), batch):
        chunk = torch.stack(tensors[i:i + batch]).to(device)
        probs = torch.softmax(model(chunk), dim=1)
        conf, idx = probs.max(dim=1)
        out.extend((int(c), float(p)) for c, p in zip(idx.cpu(), conf.cpu()))
    return out
