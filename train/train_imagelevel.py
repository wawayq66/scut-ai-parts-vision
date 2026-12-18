#!/usr/bin/env python
"""Train baseline3: frozen ResNet18 features + a linear PASS/FAIL head.

An image-level classifier cannot count, so it can only answer one question.
That question is fixed here, before training, as a single expected-count
vector; every other vector must produce status `unsupported_counts` at
inference rather than a made-up answer. The vector is recorded in the
checkpoint so the claim stays honest.

    python train/train_imagelevel.py --gt data/annotations \
        --images data/raw/20261118/images \
        --counts 1=1,2=2,3=1,4=2,5=2 --out models/baseline3.npz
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.imagefeatures import build_backbone, extract  # noqa: E402


def read_bgr(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def parse_counts(text: str) -> dict[int, int]:
    out = {}
    for part in text.split(","):
        k, _, v = part.partition("=")
        out[int(k.strip())] = int(v.strip())
    for c in range(1, 6):
        out.setdefault(c, 0)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", default="data/annotations")
    p.add_argument("--images", default="data/raw/20261118/images")
    p.add_argument("--counts", default="1=1,2=2,3=1,4=2,5=2",
                   help="the one expected-count vector this model supports")
    p.add_argument("--out", default="models/baseline3.npz")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    fixed = parse_counts(args.counts)
    print("固定期望数量:", fixed)

    gt = Path(args.gt)
    rows = list(csv.DictReader(open(gt / "ground_truth_images.csv", newline="", encoding="utf-8")))
    counts = {r["image_id"]: {c: 0 for c in range(6)} for r in rows}
    for r in csv.DictReader(open(gt / "ground_truth_objects.csv", newline="", encoding="utf-8")):
        if str(r.get("ignore", "0")).strip().lower() in {"1", "true", "yes", "y"}:
            continue
        counts[r["image_id"]][int(r["class_id"])] += 1

    def label_of(iid: str) -> int:
        c = counts[iid]
        if c[0] > 0:
            return 0  # FAIL
        return 1 if all(c[k] == fixed[k] for k in range(1, 6)) else 0

    train_idx, val_idx = [], []
    for i, r in enumerate(rows):
        (val_idx if (r.get("split") or "").strip().lower() == "val" else train_idx).append(i)

    y_all = np.array([label_of(r["image_id"]) for r in rows])
    print(f"训练 {len(train_idx)} 张 (PASS {int(y_all[train_idx].sum())}), "
          f"验证 {len(val_idx)} 张 (PASS {int(y_all[val_idx].sum())})")

    images_dir = Path(args.images)
    backbone = build_backbone(args.device)
    feats, labels = [], []
    batch_imgs, batch_rows = [], []

    def flush():
        if not batch_imgs:
            return
        feats.append(extract(backbone, batch_imgs, device=args.device))
        labels.extend(batch_rows)
        batch_imgs.clear()
        batch_rows.clear()

    for i, r in enumerate(rows):
        img = read_bgr(images_dir / r["image_id"])
        if img is None:
            continue
        batch_imgs.append(img)
        batch_rows.append(i)
        if len(batch_imgs) >= 32:
            flush()
    flush()

    if not feats:
        raise SystemExit("no images could be read")

    order = np.concatenate([np.arange(len(f)) for f in feats]) if False else None
    X = np.concatenate(feats, axis=0)
    idx = np.array(labels)
    print("特征矩阵:", X.shape)

    is_val = np.isin(idx, val_idx)
    Xtr, ytr = X[~is_val], y_all[idx[~is_val]]
    Xva, yva = X[is_val], y_all[idx[is_val]]

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    clf.fit(scaler.transform(Xtr), ytr)

    def report(name, Xs, ys):
        pred = clf.predict(scaler.transform(Xs))
        acc = float((pred == ys).mean()) if len(ys) else float("nan")
        tp = int(((pred == 1) & (ys == 1)).sum())
        fp = int(((pred == 1) & (ys == 0)).sum())
        fn = int(((pred == 0) & (ys == 1)).sum())
        tn = int(((pred == 0) & (ys == 0)).sum())
        print(f"{name}: n={len(ys)} acc={acc:.4f}  TP={tp} FP={fp} FN={fn} TN={tn}")
        return acc

    report("train", Xtr, ytr)
    if len(yva):
        report("val  ", Xva, yva)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out),
        coef=clf.coef_.astype(np.float32),
        intercept=clf.intercept_.astype(np.float32),
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
        supported_counts=np.array([fixed[k] for k in range(1, 6)], dtype=np.int32),
        classes=clf.classes_.astype(np.int32),   # 0 = FAIL, 1 = PASS
        class_names=np.array(["FAIL", "PASS"]),
    )
    print(f"\n[ok] {out}  支持的期望数量 {fixed}")
    print("注意：这个模型只回答这一个 counts 向量，其它向量在推理时必须返回 unsupported_counts。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
