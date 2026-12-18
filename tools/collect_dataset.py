#!/usr/bin/env python
"""Capture original PNGs with a calibrated inspection region and scene log.

Pilot, one fresh image after the operator finishes placing parts:
  python tools/collect_dataset.py --calibration calib/card_session_20261210/measurements.json --step 3 --out data/raw/pilot_h0 --pilot --scene s901 --counts 0 0 0 0 0 --once

Planned batch at one physical setting:
  python tools/collect_dataset.py --calibration calib/card_session_20261210/measurements.json --step 3 --out data/stage3/dev --plan data/scene_plan_stage3.csv --split train --rig-setting H0

SPACE saves, n/b move between layouts, Tab changes the view tag, q quits.
Move to a new scene only after physically rearranging the parts. Repeated
images of the same layout stay in the same scene. QC is an estimate for the
operator, and the scene sheet is not object-level ground truth.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.camera import open_camera
from tools.capture import CLASSES, LOG_FIELDS, FakeSource, check_frame, composition, expected_objects, judge, load_plan

FIELDS = LOG_FIELDS + [
    "rig_setting", "calibration_step", "roi_xyxy", "px_per_mm_for_qc",
    "exposure_us", "gain_db", "laser_mm",
    *(f"actual_{c}" for c in CLASSES), *(f"expected_{c}" for c in CLASSES),
    "noncat_parts", "noncat_count",
]
SCENE_RE = re.compile(r"s[0-9]{3,}")
VIEW_RE = re.compile(r"[A-Za-z0-9_-]+")
WINDOW = "Dataset capture"
SINGLE_PART_NAMES = {
    1: "M4 x 25 long screw",
    2: "M5 x 10 thick screw",
    3: "M4 x 10 thin screw",
    4: "M4 hex nut",
    5: "M5 flat washer",
}
MIX_PART_NAMES = ("Long", "Thick", "Thin", "Nut", "Washer")


def load_geometry(path, step, roi_x=None, roi_y=None):
    data = json.loads(path.read_text(encoding="utf-8"))
    if "profiles" in data:
        rows = [row for row in data["profiles"] if row["mechanical_step"] == step]
        if len(rows) != 1:
            raise ValueError(f"Expected one height profile for step {step}")
        w, h = data["image_size"]
        x0, y0, x1, y1 = rows[0]["roi_xyxy_px"]
        scales = rows[0]["center_px_per_mm_xy"]
    else:
        rows = [row for row in data["steps"] if row["step"] == step]
        if len(rows) != 1:
            raise ValueError(f"Expected one calibration record for step {step}")
        row = rows[0]
        w, h = row["image_size_px"]
        x0, y0, x1, y1 = row["roi_xyxy_px"]
        scales = (row["length_px_per_mm"], row["width_px_per_mm"])
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h and
            all(math.isfinite(s) and s > 0 for s in scales)):
        raise ValueError(f"Invalid image geometry in step {step}")
    if roi_x is not None:
        left, right = roi_x
        if not x0 <= left < right <= x1:
            raise ValueError(f"--roi-x must stay within the calibrated horizontal range [{x0}, {x1})")
        x0, x1 = left, right
    if roi_y is not None:
        top, bottom = roi_y
        if not y0 <= top < bottom <= y1:
            raise ValueError(f"--roi-y must stay within the calibrated vertical range [{y0}, {y1})")
        y0, y1 = top, bottom
    return (w, h), (x0, y0, x1, y1), sum(scales) / 2


def select_scenes(args):
    if args.pilot:
        if not args.scene or args.counts is None:
            raise ValueError("--pilot requires --scene and --counts (five actual quantities)")
        expected = args.expected if args.expected is not None else args.counts
        return [dict(scene_id=args.scene, split="pilot", group="pilot", views=args.view or "L1",
                     rig_setting=args.rig_setting or "",
                     noncat_parts=";".join(args.non_catalogue), noncat_count=len(args.non_catalogue),
                     **{f"actual_{c}": n for c, n in zip(CLASSES, args.counts)},
                     **{f"expected_{c}": n for c, n in zip(CLASSES, expected)})]
    if args.counts is not None or args.expected is not None or args.non_catalogue:
        raise ValueError("Manual counts and part variants are available in --pilot mode")
    plan = load_plan(args.plan)
    if args.scene and args.scene not in plan:
        raise ValueError(f"Scene {args.scene} is absent from {args.plan}")
    first = plan.get(args.scene, {})
    split = args.split or first.get("split")
    setting = args.rig_setting or first.get("rig_setting")
    if not split:
        raise ValueError("Select --split or a starting --scene from the plan")
    rows = [row for row in plan.values() if row["split"] == split]
    if not setting and any(row.get("rig_setting") for row in rows):
        raise ValueError("Select --rig-setting for a plan with multiple camera settings")
    rows = [row for row in rows if not setting or row.get("rig_setting") == setting]
    if args.test_round and any(len(views(row)) != 1 for row in rows):
        raise ValueError("A test round requires exactly one view per scene")
    if args.paired_round and any(views(row) != ["L1", "L2"] for row in rows):
        raise ValueError("A paired round requires L1+L2 views in that order for each scene")
    if args.single_round:
        rows = [row for row in rows if row["group"] == "SINGLE"]
        if any(expected_objects(row) != 1 or int(row.get("noncat_count") or 0) or len(views(row)) != 1
               for row in rows):
            raise ValueError("A single-part round requires one standard part and one view per scene")
    if args.mixed_round:
        rows = [row for row in rows if row["group"] == "MIX"]
        if any(sum(int(row[f"actual_{c}"]) > 0 for c in CLASSES) < 2
               or int(row.get("noncat_count") or 0) or len(views(row)) != 1 for row in rows):
            raise ValueError("A mixed round requires at least two standard part types and one view per scene")
    if args.noncat_round:
        groups = ["NONCAT_SINGLE", "NONCAT_MIX"]
        if args.with_standard_mix:
            groups.append("MIX")
        rows = [row for row in rows if row["group"] in groups]
        phase = {"single": "NONCAT_SINGLE", "mixed": "NONCAT_MIX"}.get(args.noncat_phase)
        if phase:
            rows = [row for row in rows if row["group"] == phase]
        for row in rows:
            standard_count = sum(int(row[f"actual_{c}"]) for c in CLASSES)
            if row["group"] == "MIX":
                if standard_count < 2 or int(row.get("noncat_count") or 0) or row.get("noncat_parts") or len(views(row)) != 1:
                    raise ValueError(f"Invalid standard mix placement in {row['scene_id']}")
                continue
            if (int(row.get("noncat_count") or 0) != 1 or not VIEW_RE.fullmatch(row.get("noncat_parts", ""))
                    or len(views(row)) != 1 or (standard_count == 0) != (row["group"] == "NONCAT_SINGLE")):
                raise ValueError(f"Invalid non-catalogue placement in {row['scene_id']}")
        rows.sort(key=lambda row: groups.index(row["group"]))
    if not rows or args.scene and args.scene not in {row["scene_id"] for row in rows}:
        raise ValueError("No matching scene in the selected split and camera setting")
    return rows


def views(row):
    tags = (row.get("views") or "L1").split("+")
    if not all(VIEW_RE.fullmatch(tag) for tag in tags):
        raise ValueError(f"Invalid view tag for {row['scene_id']}: {tags}")
    return tags


def lock_output(file):
    if os.name == "nt":
        import msvcrt

        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


class Session:
    def __init__(self, out):
        self.out = out
        self.images = out / "images"
        self.review = out / "review"
        self.metadata = out / "capture_metadata"
        log = out / "capture_log.csv"
        if log.exists():
            with log.open(newline="", encoding="utf-8") as fh:
                if next(csv.reader(fh), None) != FIELDS:
                    raise ValueError(f"Existing log at {log} uses another capture format; choose a new output folder")
        self.images.mkdir(exist_ok=True)
        self.metadata.mkdir(exist_ok=True)
        self.rows = []
        self.accepted = set()
        for path in sorted(self.metadata.glob("*.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            name = row["image_id"]
            if (self.images / name).is_file():
                self.accepted.add(name)
                self.rows.append(row)
            elif (self.review / name).is_file():
                self.rows.append(row)
        if self.rows:
            self.export_logs()

    def export_logs(self):
        csv_tmp = self.out / "capture_log.csv.tmp"
        with csv_tmp.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        csv_tmp.replace(self.out / "capture_log.csv")
        readings = {row["image_id"]: row["laser_mm"] for row in self.rows
                    if row["laser_mm"] is not None and row["image_id"] in self.accepted}
        if readings:
            tmp = self.out / "laser_mm.json.tmp"
            tmp.write_text(json.dumps(readings, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.out / "laser_mm.json")

    def unfinished_view(self, row):
        captured = {shot["light"] for shot in self.rows
                    if shot["scene_id"] == row["scene_id"] and shot["image_id"] in self.accepted}
        return next((i for i, tag in enumerate(views(row)) if tag not in captured), None)

    def accept_review(self, name):
        destination = self.images / name
        if destination.exists():
            raise FileExistsError(destination)
        (self.review / name).replace(destination)
        self.accepted.add(name)
        self.export_logs()
        print(f"[ACCEPTED] {destination}", flush=True)

    def save(self, frame, row, tag, geometry, args):
        size, (x0, y0, x1, y1), scale = geometry
        scene = row["scene_id"]
        for shot in self.rows:
            if shot["scene_id"] != scene:
                continue
            if any(int(shot[f"actual_{c}"]) != int(row[f"actual_{c}"]) for c in CLASSES) or (
                shot["noncat_parts"] != row.get("noncat_parts", "")
            ):
                raise ValueError(f"{scene} already contains a different placement; use a new scene ID")
        pattern = re.compile(rf"{re.escape(scene)}_v(\d+)_.+\.png")
        used = [int(match[1]) for directory in (self.images, self.review)
                for path in directory.glob(f"{scene}_v*.png") if (match := pattern.fullmatch(path.name))]
        view = max(used, default=0) + 1
        name = f"{scene}_v{view}_{tag}.png"
        cropped = frame[y0:y1, x0:x1]
        stats = check_frame(cropped, scale)
        planned_total = expected_objects(row)
        warnings = judge(stats, planned_total)
        dest = self.review if (args.single_round or args.mixed_round or args.noncat_round or args.test_round) and warnings else self.images
        dest.mkdir(exist_ok=True)
        photo = dest / name
        data = dict(
            image_id=name, scene_id=scene, split=row["split"], group=row["group"],
            view=view, light=tag, captured_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            width=size[0], height=size[1], **stats, expected_objects=planned_total,
            qc="ok" if not warnings else " | ".join(warnings), note=row.get("note") or composition(row),
            rig_setting=row.get("rig_setting", ""), calibration_step=args.step,
            roi_xyxy=f"{x0},{y0},{x1},{y1}", px_per_mm_for_qc=round(scale, 4),
            exposure_us=args.exposure_us, gain_db=args.gain_db, laser_mm=args.laser_mm,
            noncat_parts=row.get("noncat_parts", ""), noncat_count=row.get("noncat_count", 0),
            **{key: row[key] for c in CLASSES for key in (f"actual_{c}", f"expected_{c}")},
        )
        ok, encoded = cv2.imencode(".png", frame)
        if not ok:
            raise OSError(f"PNG encoding failed for {name}")
        pending = photo.with_suffix(".png.tmp")
        metadata = self.metadata / f"{photo.stem}.json"
        metadata_tmp = metadata.with_suffix(".json.tmp")
        pending.write_bytes(encoded.tobytes())
        metadata_tmp.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
        metadata_tmp.replace(metadata)
        pending.replace(photo)
        if dest == self.images:
            self.accepted.add(name)
        self.rows.append(data)
        self.export_logs()
        print(f"[{'REVIEW' if warnings else 'OK'}] {photo}  proposals={stats['proposed_objects']}/{planned_total}"
              f"  bg={stats['bg_level']}  clipped={stats['saturated_pct']}%", flush=True)
        for warning in warnings:
            print(warning, flush=True)
        return name, bool(warnings)


def print_scene(row):
    actual = " ".join(f"{c}:{row[f'actual_{c}']}" for c in CLASSES)
    expected = " ".join(f"{c}:{row[f'expected_{c}']}" for c in CLASSES)
    print(f"{row['scene_id']} [{row['split']}]  actual {actual}  expected {expected}"
          f"  non-catalogue: {row.get('noncat_parts') or '-'}")
    if row.get("note"):
        print(row["note"])


def get_frame(source, size):
    for _ in range(12):
        ok, frame = source.read()
        if ok and frame is not None:
            if frame.shape[:2] != size[::-1] or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"Camera frame {frame.shape} disagrees with calibration {size}")
            return frame
    raise OSError("Camera returned no usable frame in 12 attempts")


def preview(frame, roi, row, tag, last, *, headline=None, controls=None):
    canvas = frame.copy()
    x0, y0, x1, y1 = roi
    cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), (60, 225, 90), 2)
    actual = " ".join(f"{c}:{row[f'actual_{c}']}" for c in CLASSES)
    lines = (
        headline or f"{row['scene_id']}  {row['split']}  view {tag}  place {actual}  extra:{row.get('noncat_count', 0)}",
        controls or "SPACE save | n/b next/back | Tab view | q quit",
        last,
    )
    for i, line in enumerate(lines):
        origin = (12, 25 + i * 23)
        cv2.putText(canvas, line, origin, cv2.FONT_HERSHEY_SIMPLEX, .59, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, line, origin, cv2.FONT_HERSHEY_SIMPLEX, .59, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def paired_preview(frame, reference, roi, headline, controls, last):
    x0, y0, x1, y1 = roi
    margin = 24
    left, top = max(0, x0 - margin), max(0, y0 - margin)
    right, bottom = min(frame.shape[1], x1 + margin), min(frame.shape[0], y1 + margin)
    panels = []
    for image, label in ((reference, "L1 reference"), (frame, "L2 capture")):
        content = image[top:bottom, left:right].copy()
        cv2.rectangle(content, (x0 - left, y0 - top), (x1 - left - 1, y1 - top - 1), (60, 225, 90), 2)
        gray = cv2.cvtColor(image[y0:y1:4, x0:x1:4], cv2.COLOR_BGR2GRAY)
        panel = np.full((content.shape[0] + 34, content.shape[1], 3), 30, dtype=np.uint8)
        panel[34:] = content
        cv2.putText(panel, f"{label}   ROI brightness P90: {np.percentile(gray, 90):.0f}", (9, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, .61, (242, 242, 242), 1, cv2.LINE_AA)
        panels.append(panel)
    gap = np.full((panels[0].shape[0], 10, 3), 30, dtype=np.uint8)
    images = np.hstack((panels[0], gap, panels[1]))
    banner = np.full((82, images.shape[1], 3), 25, dtype=np.uint8)
    for y, line in ((23, headline), (48, controls), (73, last)):
        cv2.putText(banner, line, (9, y), cv2.FONT_HERSHEY_SIMPLEX, .67, (242, 242, 242), 1, cv2.LINE_AA)
    return np.vstack((banner, images))


def paired_round(session, rows, index, geometry, args, source):
    size, roi, _ = geometry
    x0, y0, x1, y1 = roi
    last_space_event = -math.inf
    last = ""
    ready = False

    for position in range(index, len(rows)):
        row = rows[position]
        pending = session.unfinished_view(row)
        if pending is None:
            continue
        if position != index:
            print_scene(row)
        reference = None
        if pending == 1:
            name = next(shot["image_id"] for shot in session.rows
                        if shot["scene_id"] == row["scene_id"] and shot["light"] == "L1"
                        and shot["image_id"] in session.accepted)
            reference = cv2.imread(str(session.images / name))
            if reference is None or reference.shape[:2] != size[::-1]:
                raise ValueError(f"Cannot load normal-light reference {name}")
        change_layout = position != index and pending == 0
        parts = "  ".join(f"{name} x{row[f'actual_{cid}']}" for cid, name in zip(CLASSES, MIX_PART_NAMES)
                          if int(row[f"actual_{cid}"]))
        if row.get("noncat_parts"):
            parts += f"  Extra {row['noncat_parts']} x{row['noncat_count']}"
        while pending < 2:
            tag = views(row)[pending]
            title = f"{row['rig_setting']} {position + 1}/{len(rows)} {row['scene_id']} {tag} | {parts}"
            frame = get_frame(source, size)
            if pending == 1:
                controls = "Keep parts still, dim lamp only | ROI P90 near 75 | SPACE save | Q quit"
                canvas = paired_preview(frame, reference, roi, title, controls, last)
            else:
                gray = cv2.cvtColor(frame[y0:y1:4, x0:x1:4], cv2.COLOR_BGR2GRAY)
                level = np.percentile(gray, 90)
                controls = ("Restore normal light, arrange parts, press N when ready"
                            if change_layout else "Normal light | SPACE save | Q quit")
                hint = row.get("note") or last
                canvas = preview(frame, roi, row, tag, f"ROI brightness P90: {level:.0f}  |  {hint}",
                                 headline=title, controls=controls)
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(20) & 255
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
            if not ready:
                print(f"Live preview ready. ROI xyxy: {roi}", flush=True)
                ready = True
            if change_layout and key in (ord("n"), ord("N")):
                change_layout = False
            if key != 32:
                continue
            now = time.monotonic()
            held = now - last_space_event < 0.85
            last_space_event = now
            if change_layout or held:
                continue
            name, _ = session.save(frame, row, tag, geometry, args)
            last = f"Saved {name}"
            if pending == 0:
                reference = frame
            pending += 1
    print("Paired round complete", flush=True)


def planned_round(session, rows, index, geometry, args, source, references=None):
    layouts = [tuple(int(row[f"actual_{c}"]) for c in CLASSES) for row in rows]
    variants = [row.get("noncat_parts", "") for row in rows]
    skipped_variants = set()
    skipped_test_scenes = []
    switch_part = False
    review = None
    last = ""
    last_space_event = -math.inf
    ready = False
    while index is not None:
        row = rows[index]
        layout = layouts[index]
        variant = variants[index]
        frame = get_frame(source, geometry[0])
        if review:
            controls = "Check saved image: A keep | R retake | Q quit"
        elif switch_part:
            controls = ("Rearrange for next scene | N ready | S skip scene | Q quit" if args.test_round
                        else "CHANGE LAYOUT. Press N when the parts shown above are in place.")
        elif args.test_round:
            controls = "SPACE save and advance | S skip scene | Q quit"
        elif args.noncat_round and variant:
            controls = "Rearrange inside green box | SPACE save | S skip this variant | Q quit"
        elif args.mixed_round or args.noncat_round:
            controls = "Rearrange parts inside green box, then tap SPACE | Q quit"
        else:
            controls = "Reposition the part, then tap SPACE to save | Q quit"
        if args.test_round or args.mixed_round or args.noncat_round:
            parts = "  ".join(f"{name} x{n}" for name, n in zip(MIX_PART_NAMES, layout) if n)
            if args.test_round:
                extra = f"  Extra {variant}" if variant else ""
                title = f"Test {row['rig_setting']}/{views(row)[0]}  {index + 1}/{len(rows)}  {row['scene_id']}  |  {parts}{extra}"
            elif args.noncat_round and variant:
                phase = "Single" if row["group"] == "NONCAT_SINGLE" else "Mix"
                title = f"{phase} {index + 1}/{len(rows)}  {row['scene_id']}  |  Extra {variant} x1  {parts}"
            elif args.noncat_round:
                title = f"Standard mix {index + 1}/{len(rows)}  {row['scene_id']}  |  {parts}"
            else:
                title = f"Mix {index + 1}/{len(rows)}  {row['scene_id']}  |  {parts}"
        else:
            class_id = CLASSES[layout.index(1)]
            order = layouts[:index + 1].count(layout)
            title = f"{SINGLE_PART_NAMES[class_id]}  {order}/{layouts.count(layout)}  {row['scene_id']}"
        current = review[1] if review else frame
        if references is not None:
            canvas = paired_preview(current, references[row["scene_id"]], geometry[1], title, controls, last)
        else:
            canvas = preview(current, geometry[1], row, views(row)[0], last, headline=title, controls=controls)
        cv2.imshow(WINDOW, canvas)
        key = (cv2.waitKey(20) & 255)
        if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return
        if not ready:
            print(f"Live preview ready. ROI xyxy: {geometry[1]}", flush=True)
            ready = True
        now = time.monotonic()
        space_ready = key == 32 and now - last_space_event >= 0.85
        if key == 32:
            last_space_event = now
        skip = review is None and key in (ord("s"), ord("S"))
        skip_scene = args.test_round and skip
        skip_variant = args.noncat_round and bool(variant) and skip
        if skip_scene:
            skipped_test_scenes.append(row["scene_id"])
            last = f"Skipped {row['scene_id']}; still pending for resume."
        elif skip_variant:
            skipped_variants.add(variant)
            last = f"Skipped {variant} for this session."
        elif switch_part:
            if key in (ord("n"), ord("N")):
                switch_part = False
            continue
        elif review:
            if key in (ord("r"), ord("R")):
                review = None
                last = "Retake requested. Reposition before capture."
                continue
            if key not in (ord("a"), ord("A")):
                continue
            name, _ = review
            session.accept_review(name)
            review = None
        elif space_ready:
            name, warned = session.save(frame, row, views(row)[0], geometry, args)
            if warned:
                review = (name, frame.copy())
                shot = session.rows[-1]
                count = f"{shot['proposed_objects']}/{shot['expected_objects']}"
                last = f"REVIEW: {count} proposals | bg {shot['bg_level']} | clipped {shot['saturated_pct']}%"
                continue
        else:
            continue

        if not (skip_variant or skip_scene):
            last = f"Saved {name}"
        index = next((i for i in range(index + 1, len(rows))
                      if variants[i] not in skipped_variants and session.unfinished_view(rows[i]) is not None), None)
        if index is None:
            if args.test_round:
                pending = f"; pending: {', '.join(skipped_test_scenes)}" if skipped_test_scenes else ""
                print(f"Test round finished{pending}", flush=True)
            elif args.noncat_round:
                status = "ended with skipped variants" if skipped_variants else "complete"
                round_name = "Follow-up" if args.with_standard_mix else "Non-catalogue"
                print(f"{round_name} round {status}", flush=True)
            else:
                print("Mixed-part round complete" if args.mixed_round else "Single-part round complete", flush=True)
        else:
            switch_part = args.test_round or layouts[index] != layout or variants[index] != variant
            if switch_part:
                print_scene(rows[index])


def collect(session, rows, geometry, args):
    if args.scene:
        index = next(i for i, row in enumerate(rows) if row["scene_id"] == args.scene)
    else:
        index = next((i for i, row in enumerate(rows) if session.unfinished_view(row) is not None), None)
        if index is None:
            print("All scenes in this split and setting have a recorded image for every planned view")
            return
    row = rows[index]
    tags = views(row)
    if args.view and args.view not in tags:
        raise ValueError(f"{args.view} is not a view of {row['scene_id']}: {tags}")
    if args.once and len(tags) > 1 and not args.view:
        raise ValueError("--once requires --view for a scene with multiple views")
    armed = tags.index(args.view) if args.view else (session.unfinished_view(row) or 0)
    print_scene(row)
    references = None
    if args.reference_images is not None:
        references = {}
        for scene in rows:
            key = scene["scene_id"]
            files = list(args.reference_images.glob(f"{key}_*_L1.png"))
            if len(files) != 1:
                raise ValueError(f"Expected exactly one L1 reference image for {key}")
            reference = cv2.imread(str(files[0]))
            if reference is None or reference.shape[:2] != geometry[0][::-1]:
                raise ValueError(f"Invalid L1 reference image geometry: {files[0]}")
            references[key] = reference
    if args.fake:
        source = FakeSource(expected_objects(row))
    else:
        width, height = geometry[0]
        source = open_camera(args.kind, index=args.index, width=width, height=height,
                             exposure_us=args.exposure_us, gain_db=args.gain_db)
    try:
        if args.once:
            for _ in range(8):
                frame = get_frame(source, geometry[0])
            session.save(frame, row, tags[armed], geometry, args)
            return
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        window_size = (1320, 620) if references is not None or args.paired_round else (960, 768)
        cv2.resizeWindow(WINDOW, *window_size)
        if args.paired_round:
            paired_round(session, rows, index, geometry, args, source)
            return
        if args.single_round or args.mixed_round or args.noncat_round or args.test_round:
            planned_round(session, rows, index, geometry, args, source, references)
            return
        last = ""
        ready = False
        while True:
            frame = get_frame(source, geometry[0])
            headline = None
            if args.split == "test":
                parts = "  ".join(f"{name} x{row[f'actual_{cid}']}" for cid, name in zip(CLASSES, MIX_PART_NAMES)
                                  if int(row[f"actual_{cid}"]))
                extra = row.get("noncat_parts")
                if extra:
                    parts += f"  Extra {extra}"
                headline = f"Test {row.get('rig_setting', '')}/{tags[armed]}  {row['scene_id']}  |  {parts}"
            cv2.imshow(WINDOW, preview(frame, geometry[1], row, tags[armed], last, headline=headline))
            key = cv2.waitKey(20) & 255
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if not ready:
                print(f"Live preview ready. ROI xyxy: {geometry[1]}", flush=True)
                ready = True
            if key == 32:
                name, review = session.save(frame, row, tags[armed], geometry, args)
                last = f"{'REVIEW' if review else 'OK'}  {name}"
            elif key == 9:
                armed = (armed + 1) % len(tags)
            elif key in (ord("n"), ord("b")):
                next_index = index + (1 if key == ord("n") else -1)
                if 0 <= next_index < len(rows):
                    index = next_index
                    row = rows[index]
                    tags, armed = views(row), session.unfinished_view(row) or 0
                    print_scene(row)
    finally:
        source.release()
        if not args.once:
            cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", type=Path)
    mode.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True, help="physical step in the card calibration")
    parser.add_argument("--scene", help="start here, or resume at the first incomplete scene")
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--rig-setting", help="plan setting such as H0, H1 or H2")
    parser.add_argument("--counts", nargs=5, type=int, help="pilot actual counts for class IDs 1 to 5")
    parser.add_argument("--expected", nargs=5, type=int, help="optional pilot expected counts")
    parser.add_argument("--non-catalogue", nargs="+", default=[], help="pilot part variants, one entry per piece")
    parser.add_argument("--view", help="starting view; required for --once when multiple views are planned")
    parser.add_argument("--once", action="store_true", help="take one fresh frame after camera warm-up")
    rounds = parser.add_mutually_exclusive_group()
    rounds.add_argument("--single-round", action="store_true",
                        help="auto-advance only SINGLE scenes, holding at class changes or QC warnings")
    rounds.add_argument("--mixed-round", action="store_true",
                        help="auto-advance only MIX scenes, holding at layout changes or QC warnings")
    rounds.add_argument("--noncat-round", action="store_true",
                        help="capture non-catalogue singles and then mixed scenes")
    rounds.add_argument("--test-round", action="store_true",
                        help="save one view per test scene, then prompt for the next layout")
    rounds.add_argument("--paired-round", action="store_true",
                        help="save normal and weak light views of each placement before advancing")
    parser.add_argument("--reference-images", type=Path,
                        help="show each test scene's saved normal-light reference beside the live frame")
    parser.add_argument("--noncat-phase", choices=("single", "mixed"),
                        help="limit a non-catalogue round to just singles or just mixed scenes")
    parser.add_argument("--with-standard-mix", action="store_true",
                        help="append pure standard MIX scenes to a full non-catalogue round")
    parser.add_argument("--roi-x", nargs=2, type=int, metavar=("LEFT", "RIGHT"),
                        help="trim the calibrated ROI horizontally in original image pixels")
    parser.add_argument("--roi-y", nargs=2, type=int, metavar=("TOP", "BOTTOM"),
                        help="trim the calibrated ROI vertically in original image pixels")
    parser.add_argument("--kind", choices=("genicam", "cv"), default="genicam")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--exposure-us", type=float, default=1900)
    parser.add_argument("--gain-db", type=float, default=0)
    parser.add_argument("--laser-mm", type=float, help="actual laser reading if available")
    parser.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.scene and not SCENE_RE.fullmatch(args.scene):
        parser.error("--scene must look like s301")
    if (args.single_round or args.mixed_round or args.noncat_round or args.test_round or args.paired_round) and (
            args.once or args.pilot or args.scene or args.view):
        parser.error("Round modes resume a planned batch; omit --once, --pilot, --scene and --view")
    if (args.test_round or args.paired_round) and args.split != "test":
        parser.error("--test-round and --paired-round require --split test")
    if args.reference_images is not None and not args.test_round:
        parser.error("--reference-images requires --test-round")
    if args.noncat_phase and not args.noncat_round:
        parser.error("--noncat-phase requires --noncat-round")
    if args.with_standard_mix and (not args.noncat_round or args.noncat_phase):
        parser.error("--with-standard-mix requires --noncat-round without --noncat-phase")
    if min([0, *(args.counts or []), *(args.expected or [])]) < 0:
        parser.error("counts must be non-negative")
    if not all(math.isfinite(n) for n in (args.exposure_us, args.gain_db)) or args.exposure_us <= 0:
        parser.error("exposure must be positive and gain must be finite")
    if args.laser_mm is not None and (not math.isfinite(args.laser_mm) or args.laser_mm <= 0):
        parser.error("--laser-mm must be positive and finite")
    try:
        geometry = load_geometry(args.calibration, args.step, args.roi_x, args.roi_y)
        rows = select_scenes(args)
        if not all(SCENE_RE.fullmatch(row["scene_id"]) and views(row) for row in rows):
            raise ValueError("Scene names must look like s301")
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / ".capture.lock").open("a+b") as token:
            lock_output(token)
            session = Session(args.out)
            if session.rows and any((shot["split"] == "pilot") != args.pilot for shot in session.rows):
                raise ValueError("Use separate output folders for pilot and planned captures")
            collect(session, rows, geometry, args)
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"Capture stopped: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
