#!/usr/bin/env python
"""Train the crop classifier that baseline2 uses.

The proposals are class-agnostic -- segmentation only says "something darker
than the board is here". All the class information has to come from this
network, so it is trained on the tight ground-truth boxes, split by image so a
crop from a validation scene never trains the model.

    python train/train_crop.py --gt data/annotations \
        --images data/raw/20261118/images --out models/baseline2_crop.pt

Writes a checkpoint holding both the weights and the class order, because a
weight file without its class order is a random number generator.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from src.cropping import build_model, build_transform, crop_canvas  # noqa: E402


class CropDataset(Dataset):
    """Crops for training and validation.

    `box_jitter` grows the box by a random factor before cutting. Segmentation
    boxes inherit the part's shadow, whose width is roughly constant in pixels,
    so small parts arrive with boxes inflated far more than large ones (a nut
    comes in at ~1.9x its true area, a 26 mm screw at ~1.2x). Training only on
    one inflation level teaches the classifier a size cue that does not exist
    at inference; jittering the box makes the part's own scale the thing that
    carries the information.
    """

    def __init__(self, samples, images_dir: Path, train: bool, box_jitter: float = 0.0):
        self.samples = samples
        self.images_dir = images_dir
        self.tf = build_transform(train=train)
        self.box_jitter = box_jitter if train else 0.0
        self.cache: dict[str, np.ndarray] = {}

    def __len__(self):
        return len(self.samples)

    def _image(self, name):
        if name not in self.cache:
            data = np.fromfile(str(self.images_dir / name), dtype=np.uint8)
            self.cache[name] = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return self.cache[name]

    def __getitem__(self, i):
        name, box, label = self.samples[i]
        if self.box_jitter > 0:
            grow = 1.0 + float(np.random.uniform(0.0, self.box_jitter))
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            hw, hh = (box[2] - box[0]) * grow / 2.0, (box[3] - box[1]) * grow / 2.0
            box = (cx - hw, cy - hh, cx + hw, cy + hh)
        crop = crop_canvas(self._image(name), box)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return self.tf(rgb), torch.tensor(label, dtype=torch.long)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", default="data/annotations")
    p.add_argument("--images", default="data/raw/20261118/images")
    p.add_argument("--out", default="models/baseline2_crop.pt")
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--source", default="proposals", choices=["proposals", "gt"],
                   help="train on segmentation proposals (what inference sees) or on GT boxes")
    p.add_argument("--box-jitter", type=float, default=0.45,
                   help="randomly grow the training box by up to this fraction")
    args = p.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    gt = Path(args.gt)
    images_dir = Path(args.images)
    splits = {}
    with open(gt / "ground_truth_images.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            splits[r["image_id"]] = (r.get("split") or "train").strip().lower()

    boxes_by_image: dict[str, list] = {}
    with open(gt / "ground_truth_objects.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if str(r.get("ignore", "0")).strip().lower() in {"1", "true", "yes", "y"}:
                continue
            boxes_by_image.setdefault(r["image_id"], []).append(
                (r["object_id"], int(r["class_id"]),
                 (float(r["xmin"]), float(r["ymin"]), float(r["xmax"]), float(r["ymax"]))))

    train_samples, val_samples = [], []
    if args.source == "gt":
        for iid, objs in boxes_by_image.items():
            target = val_samples if splits.get(iid) == "val" else train_samples
            for _oid, cid, box in objs:
                target.append((iid, box, cid))
    else:
        # Train on the boxes the backend will actually see. Segmentation boxes
        # include the part's shadow and are looser than a hand-drawn box; a
        # classifier trained only on tight boxes learns the wrong size cue and
        # labels nuts as thick screws at inference.
        from propose import boxes as find_boxes, drop_border, flat_field, segment, split_touching

        stats = Counter()
        for iid, objs in boxes_by_image.items():
            path = images_dir / iid
            data = np.fromfile(str(path), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            mask, _ = split_touching(segment(gray, flat=True))
            props = drop_border(find_boxes(mask, 2.0 * 6.25 ** 2, 1500.0 * 6.25 ** 2),
                                gray.shape, 4.0 * 6.25)
            target = val_samples if splits.get(iid) == "val" else train_samples
            for box in props:
                px0, py0, px1, py1 = box[:4]
                best_iou, best_cid = 0.0, None
                for _oid, cid, g in objs:
                    ix0, iy0 = max(px0, g[0]), max(py0, g[1])
                    ix1, iy1 = min(px1, g[2]), min(py1, g[3])
                    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
                    inter = iw * ih
                    if inter <= 0:
                        continue
                    union = (px1 - px0) * (py1 - py0) + (g[2] - g[0]) * (g[3] - g[1]) - inter
                    iou = inter / union if union > 0 else 0.0
                    if iou > best_iou:
                        best_iou, best_cid = iou, cid
                if best_cid is None or best_iou < 0.5:
                    stats["unmatched"] += 1
                    continue
                target.append((iid, (px0, py0, px1, py1), best_cid))
                stats["matched"] += 1
        print(f"提议框匹配: 匹配 {stats['matched']}, 未匹配 {stats['unmatched']} (IoU<0.5)")

    print(f"训练 {len(train_samples)} 个裁剪, 验证 {len(val_samples)} 个裁剪")
    print("训练集类别分布:", dict(sorted(Counter(s[2] for s in train_samples).items())))
    print("验证集类别分布:", dict(sorted(Counter(s[2] for s in val_samples).items())))
    if not train_samples:
        raise SystemExit("no training crops; check --gt and --images")

    # Class 0 has no examples yet; training a head for it would produce a class
    # that never fires. Keep the slot so the class order still matches the
    # catalogue and report its emptiness instead of hiding it.
    counts = Counter(s[2] for s in train_samples)
    weight = torch.tensor([0.0 if counts.get(c, 0) == 0 else 1.0 for c in range(6)])
    present = int(weight.sum())
    print(f"有样本的类别数: {present}/6" + ("" if present == 6 else "  <- 缺失类别将永远不被预测"))

    train_ds = CropDataset(train_samples, images_dir, train=True, box_jitter=args.box_jitter)
    val_ds = CropDataset(val_samples, images_dir, train=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    device = torch.device(args.device)
    model = build_model(6, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossfn = nn.CrossEntropyLoss()

    best_acc, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = lossfn(model(xb), yb)
            loss.backward()
            opt.step()
            running += float(loss) * len(xb)
            seen += len(xb)
        sched.step()

        model.eval()
        correct = total = 0
        confusion = np.zeros((6, 6), dtype=int)
        with torch.no_grad():
            for xb, yb in val_dl:
                pred = model(xb.to(device)).argmax(1).cpu()
                for t, q in zip(yb.tolist(), pred.tolist()):
                    confusion[t][q] += 1
                correct += int((pred == yb).sum())
                total += len(yb)
        acc = correct / max(1, total)
        print(f"epoch {epoch:2d}  loss {running / max(1, seen):.4f}  val_acc {acc:.4f}")
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if val_samples:
        names = ["non_catalogue", "long_screw", "thick_screw", "thin_screw", "hex_nut", "flat_washer"]
        print("\n验证集混淆矩阵 (行=真实, 列=预测)")
        print("%-15s" % "" + "".join(f"{n[:10]:>12s}" for n in names))
        for i, n in enumerate(names):
            print(f"{n:15s}" + "".join(f"{v:12d}" for v in confusion[i]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "classes": ["non_catalogue", "long_screw", "thick_screw", "thin_screw", "hex_nut", "flat_washer"],
        "crop_size": 192,
        "val_acc": best_acc,
    }, str(out))
    print(f"\nbest val_acc {best_acc:.4f} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
