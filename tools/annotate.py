#!/usr/bin/env python
"""Keyboard-driven annotation reviewer.

Workflow is built around one assumption: `tools/propose.py` has already put a
box on almost every part, so the human's job is to *confirm* rather than draw.
Assigning a class therefore auto-advances the selection, and a typical 8-part
image costs 8 keystrokes.

    python tools/annotate.py --images data/images \
        --proposals data/annotations/proposals.csv \
        --objects data/annotations/ground_truth_objects.csv \
        --images-csv data/annotations/ground_truth_images.csv

Keys
----
    1 2 3 4 5 0   assign class to the selected box and advance
    Tab / s       select next box
    d / Del       delete the selected box
    i             toggle the `ignore` flag on the selected box
    n / Enter     save and go to the next image
    b             save and go to the previous image
    u             undo the last action on this image
    r             reload proposals for this image (discards manual edits)
    p             cycle annotation_status: ok -> partial -> undetermined
    q / Esc       save and quit

Mouse
-----
    click        select a box
    drag empty   draw a new box
    drag inside  move the selected box
    drag corner  resize the selected box
    right click  delete the box under the cursor

Notes
-----
* The output schema matches `docs/标注规范.md` section 8.
* `image_label` is written empty: it depends on the `expected_counts` used for
  a given evaluation, so it is derived by `tools/derive_labels.py` and must be
  regenerated whenever the counts change. Object annotations never change.
* Files are rewritten atomically after every image, so a crash costs one image.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
OBJECTS_FIELDS = ["image_id", "object_id", "class_id", "xmin", "ymin", "xmax", "ymax", "ignore"]
IMAGES_FIELDS = ["image_id", "scene_id", "split", "width", "height", "annotation_status",
                 "count_1", "count_2", "count_3", "count_4", "count_5",
                 "non_catalogue_count", "image_label"]

CLASS_COLORS = {
    0: (60, 60, 230),
    1: (80, 200, 80),
    2: (235, 150, 50),
    3: (230, 220, 60),
    4: (60, 200, 235),
    5: (225, 80, 225),
    -1: (190, 190, 190),
}
CLASS_NAMES = {0: "non_cat", 1: "long", 2: "thick", 3: "thin", 4: "hexnut", 5: "washer", -1: "?"}


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    cid: int = -1
    ignore: bool = False

    def as_tuple(self):
        return (self.x0, self.y0, self.x1, self.y1)


@dataclass
class ImageState:
    image_id: str
    scene_id: str
    split: str
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)
    status: str = "ok"
    dirty: bool = False
    visited: bool = False


def _norm(b: Box) -> Box:
    b.x0, b.x1 = min(b.x0, b.x1), max(b.x0, b.x1)
    b.y0, b.y1 = min(b.y0, b.y1), max(b.y0, b.y1)
    return b


def _inside(b: Box, x: float, y: float, pad: float = 0.0) -> bool:
    return b.x0 - pad <= x <= b.x1 + pad and b.y0 - pad <= y <= b.y1 + pad


def _corner_hit(b: Box, x: float, y: float, r: float):
    for name, cx, cy in (("tl", b.x0, b.y0), ("tr", b.x1, b.y0),
                         ("bl", b.x0, b.y1), ("br", b.x1, b.y1)):
        if abs(x - cx) <= r and abs(y - cy) <= r:
            return name
    return None


def scene_from_name(image_id: str) -> str:
    m = re.match(r"(s\d+)", image_id)
    return m.group(1) if m else Path(image_id).stem


def load_scene_map(path: str | None) -> dict[str, dict]:
    if not path:
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[row["image_id"]] = row
    return out


def load_proposals(path: str | None) -> dict[str, list[Box]]:
    out: dict[str, list[Box]] = {}
    if not path or not Path(path).exists():
        return out
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out.setdefault(row["image_id"], []).append(
                Box(float(row["xmin"]), float(row["ymin"]), float(row["xmax"]), float(row["ymax"]))
            )
    return out


def load_objects(path: str | None) -> dict[str, list[Box]]:
    out: dict[str, list[Box]] = {}
    if not path or not Path(path).exists():
        return out
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out.setdefault(row["image_id"], []).append(
                Box(float(row["xmin"]), float(row["ymin"]), float(row["xmax"]), float(row["ymax"]),
                    cid=int(row["class_id"]),
                    ignore=str(row.get("ignore", "0")).strip().lower() in {"1", "true", "yes"})
            )
    return out


def load_meta(path: str | None) -> dict[str, dict]:
    out = {}
    if not path or not Path(path).exists():
        return out
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[row["image_id"]] = row
    return out


class Annotator:
    def __init__(self, args):
        self.args = args
        self.files = sorted(f for f in Path(args.images).iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
        if not self.files:
            raise SystemExit(f"no images in {args.images}")

        self.proposals = load_proposals(args.proposals)
        self.saved_objects = load_objects(args.objects)
        self.saved_meta = load_meta(args.images_csv)
        self.scene_map = load_scene_map(args.scenes)

        self.states: dict[str, ImageState] = {}
        self.order = [f.name for f in self.files]
        self.idx = 0
        self.sel = -1
        self.history: list[list[Box]] = []
        self.mode = None            # None | "new" | "move" | "resize"
        self.corner = None
        self.drag_from = (0.0, 0.0)
        self.drag_origin = None
        self.preview = None
        self.painted = None
        self.scale = args.scale

    # -- state -------------------------------------------------------------
    def state(self, i: int | None = None) -> ImageState:
        i = self.idx if i is None else i
        name = self.order[i]
        if name not in self.states:
            if name in self.saved_objects:
                boxes = [Box(*b.as_tuple(), b.cid, b.ignore) for b in self.saved_objects[name]]
            else:
                boxes = [Box(*b.as_tuple()) for b in self.proposals.get(name, [])]
            meta = self.saved_meta.get(name, {})
            scene = meta.get("scene_id") or self.scene_map.get(name, {}).get("scene_id") or scene_from_name(name)
            split = meta.get("split") or self.scene_map.get(name, {}).get("split", "") or ""
            img = cv2.imread(str(Path(self.args.images) / name), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            self.states[name] = ImageState(name, scene, split, w, h, boxes,
                                           status=meta.get("annotation_status", "ok") or "ok")
        return self.states[name]

    def push_history(self):
        st = self.state()
        self.history.append([Box(*b.as_tuple(), b.cid, b.ignore) for b in st.boxes])
        if len(self.history) > 50:
            self.history.pop(0)

    # -- persistence -------------------------------------------------------
    def save(self):
        obj_path = Path(self.args.objects)
        img_path = Path(self.args.images_csv)
        obj_path.parent.mkdir(parents=True, exist_ok=True)

        obj_rows, img_rows = [], []
        for i, name in enumerate(self.order):
            # States are created lazily, so images the operator did not open in
            # this session would be dropped from the CSVs on save. Materialise
            # every image first: previously saved boxes come back from
            # saved_objects and are written unchanged.
            st = self.state(i)
            counts = {c: 0 for c in range(6)}
            real = 0
            for b in st.boxes:
                if b.cid < 0:
                    continue
                real += 1
                if not b.ignore:
                    counts[b.cid] = counts.get(b.cid, 0) + 1
            for oid, b in enumerate((b for b in st.boxes if b.cid >= 0), start=1):
                obj_rows.append(dict(image_id=st.image_id, object_id=oid, class_id=b.cid,
                                     xmin=int(round(b.x0)), ymin=int(round(b.y0)),
                                     xmax=int(round(b.x1)), ymax=int(round(b.y1)),
                                     ignore=int(b.ignore)))
            if real == 0 and not st.dirty and not st.visited and name not in self.saved_meta:
                continue  # never opened: not annotated yet
            img_rows.append(dict(image_id=st.image_id, scene_id=st.scene_id, split=st.split,
                                 width=st.width, height=st.height, annotation_status=st.status,
                                 **{f"count_{c}": counts[c] for c in range(1, 6)},
                                 non_catalogue_count=counts[0], image_label=""))

        self._write(obj_path, OBJECTS_FIELDS, obj_rows)
        self._write(img_path, IMAGES_FIELDS, img_rows)

    @staticmethod
    def _write(path: Path, fields, rows):
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)

    # -- rendering ---------------------------------------------------------
    def render(self):
        st = self.state()
        src = cv2.imread(str(Path(self.args.images) / st.image_id), cv2.IMREAD_COLOR)
        img = cv2.resize(src, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

        for i, b in enumerate(st.boxes):
            color = CLASS_COLORS.get(b.cid, CLASS_COLORS[-1])
            p0 = (int(b.x0 * self.scale), int(b.y0 * self.scale))
            p1 = (int(b.x1 * self.scale), int(b.y1 * self.scale))
            thick = 3 if i == self.sel else 1
            cv2.rectangle(img, p0, p1, color, thick)
            label = CLASS_NAMES.get(b.cid, "?") + ("!" if b.ignore else "")
            ty = max(14, p0[1] - 4)
            cv2.putText(img, label, (p0[0] + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            if b.ignore:
                cv2.line(img, p0, p1, color, 1, cv2.LINE_AA)

        if self.mode == "new" and self.preview is not None:
            cv2.rectangle(img, self.preview[0], self.preview[1], (255, 255, 255), 1)

        counts = {c: 0 for c in range(6)}
        unassigned = 0
        for b in st.boxes:
            if b.cid < 0:
                unassigned += 1
            elif not b.ignore:
                counts[b.cid] += 1
        bar = (f"[{self.idx + 1}/{len(self.order)}] {st.image_id}  scene={st.scene_id}  "
               f"status={st.status}\n"
               f"1:{counts[1]} 2:{counts[2]} 3:{counts[3]} 4:{counts[4]} 5:{counts[5]} "
               f"0:{counts[0]}  unassigned:{unassigned}  boxes:{len(st.boxes)}")
        y = 18
        for line in bar.split("\n"):
            cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            y += 20

        help_text = "1-5 class  0 noncat  Tab next  d del  i ignore  n next-img  p status  u undo  q quit"
        h, w = img.shape[:2]
        cv2.putText(img, help_text, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, help_text, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
        return img

    def advance_selection(self):
        st = self.state()
        start = self.sel + 1
        for k in range(len(st.boxes)):
            i = (start + k) % len(st.boxes)
            if st.boxes[i].cid < 0:
                self.sel = i
                return
        self.sel = min(self.sel, len(st.boxes) - 1)

    # -- mouse -------------------------------------------------------------
    def on_mouse(self, event, x, y, flags, param):
        st = self.state()
        ix, iy = x / self.scale, y / self.scale

        if event == cv2.EVENT_LBUTTONDOWN:
            hit = None
            if 0 <= self.sel < len(st.boxes):
                corner = _corner_hit(st.boxes[self.sel], ix, iy, 8 / self.scale)
                if corner:
                    self.push_history()
                    self.mode, self.corner = "resize", corner
                    self.drag_origin = Box(*st.boxes[self.sel].as_tuple())
                    return
            for i in range(len(st.boxes) - 1, -1, -1):
                if _inside(st.boxes[i], ix, iy):
                    hit = i
                    break
            if hit is not None:
                self.sel = hit
                self.push_history()
                self.mode = "move"
                self.drag_from = (ix, iy)
                self.drag_origin = Box(*st.boxes[hit].as_tuple())
            else:
                self.mode = "new"
                self.drag_from = (ix, iy)
                self.preview = ((x, y), (x, y))

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.mode == "new":
                self.preview = ((int(self.drag_from[0] * self.scale), int(self.drag_from[1] * self.scale)), (x, y))
            elif self.mode == "move" and self.drag_origin is not None:
                dx, dy = ix - self.drag_from[0], iy - self.drag_from[1]
                b = st.boxes[self.sel]
                b.x0, b.x1 = self.drag_origin.x0 + dx, self.drag_origin.x1 + dx
                b.y0, b.y1 = self.drag_origin.y0 + dy, self.drag_origin.y1 + dy
            elif self.mode == "resize" and self.drag_origin is not None:
                b, o = st.boxes[self.sel], self.drag_origin
                if "l" in self.corner:
                    b.x0 = ix
                if "r" in self.corner:
                    b.x1 = ix
                if "t" in self.corner:
                    b.y0 = iy
                if "b" in self.corner:
                    b.y1 = iy

        elif event == cv2.EVENT_LBUTTONUP:
            if self.mode == "new":
                x0, y0 = self.drag_from
                if abs(ix - x0) > 4 and abs(iy - y0) > 4:
                    self.push_history()
                    st.boxes.append(_norm(Box(x0, y0, ix, iy)))
                    self.sel = len(st.boxes) - 1
                    st.dirty = True
                self.preview = None
            elif self.mode in ("move", "resize"):
                st.boxes[self.sel] = _norm(st.boxes[self.sel])
                st.dirty = True
            self.mode = None
            self.corner = None
            self.drag_origin = None

        elif event == cv2.EVENT_RBUTTONDOWN:
            for i in range(len(st.boxes) - 1, -1, -1):
                if _inside(st.boxes[i], ix, iy):
                    self.push_history()
                    st.boxes.pop(i)
                    self.sel = min(self.sel, len(st.boxes) - 1)
                    st.dirty = True
                    break

    # -- main loop ---------------------------------------------------------
    def run(self):
        if self.args.start:
            for i, name in enumerate(self.order):
                if name == self.args.start:
                    self.idx = i
                    break

        win = "annotate"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self.on_mouse)

        while True:
            cv2.imshow(win, self.render())
            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue

            st = self.state()
            if key in (ord("q"), 27):
                self.save()
                break
            elif ord("0") <= key <= ord("5"):
                if 0 <= self.sel < len(st.boxes):
                    self.push_history()
                    st.boxes[self.sel].cid = key - ord("0")
                    st.dirty = True
                    self.advance_selection()
            elif key == 9 or key == ord("s"):  # Tab
                if st.boxes:
                    self.sel = (self.sel + 1) % len(st.boxes)
            elif key in (ord("d"), 8, 127):
                if 0 <= self.sel < len(st.boxes):
                    self.push_history()
                    st.boxes.pop(self.sel)
                    self.sel = min(self.sel, len(st.boxes) - 1)
                    st.dirty = True
            elif key == ord("i"):
                if 0 <= self.sel < len(st.boxes):
                    self.push_history()
                    st.boxes[self.sel].ignore = not st.boxes[self.sel].ignore
                    st.dirty = True
            elif key == ord("p"):
                order = ["ok", "partial", "undetermined"]
                st.status = order[(order.index(st.status) + 1) % 3]
                st.dirty = True
            elif key == ord("u"):
                if self.history:
                    st.boxes = self.history.pop()
                    st.dirty = True
            elif key == ord("r"):
                self.proposals = load_proposals(self.args.proposals)
                st.boxes = [Box(*b.as_tuple()) for b in self.proposals.get(st.image_id, [])]
                self.sel = -1
                st.dirty = True
            elif key in (ord("n"), 13, 32):
                st.visited = True
                self.save()
                self.history = []
                if self.idx + 1 >= len(self.order):
                    print("last image reached")
                    break
                self.idx += 1
                self.sel = -1
            elif key == ord("b"):
                st.visited = True
                self.save()
                self.history = []
                if self.idx > 0:
                    self.idx -= 1
                self.sel = -1

        cv2.destroyAllWindows()
        self.save()
        done = sum(1 for s in self.states.values() if s.boxes or s.dirty or s.visited)
        print(f"saved {done} annotated images -> {self.args.objects}")
        unassigned = sum(1 for s in self.states.values() for b in s.boxes if b.cid < 0)
        if unassigned:
            print(f"WARNING: {unassigned} boxes still unassigned (dropped on save)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True)
    p.add_argument("--proposals", default=None)
    p.add_argument("--objects", required=True, help="ground_truth_objects.csv (created if absent)")
    p.add_argument("--images-csv", required=True, help="ground_truth_images.csv (created if absent)")
    p.add_argument("--scenes", default=None, help="optional CSV with image_id,scene_id,split")
    p.add_argument("--scale", type=float, default=0.78)
    p.add_argument("--start", default=None, help="resume at this image_id")
    args = p.parse_args(argv)
    Annotator(args).run()


if __name__ == "__main__":
    main()
