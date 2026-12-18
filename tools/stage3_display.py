"""Video-friendly overlay for the calibrated bench. Detection IDs stay internal."""

from collections import Counter

import cv2
import numpy as np

from src.catalog import TARGET_IDS
from src.decision import decide_label


PART_NAMES = {
    0: "Non-catalogue",
    1: "M4 x 25",
    2: "M5 x 10",
    3: "M4 x 10",
    4: "M4 hex nut",
    5: "M5 flat washer",
}
PART_COLORS = {
    0: (113, 116, 251),
    1: (110, 229, 149),
    2: (250, 196, 106),
    3: (241, 156, 221),
    4: (110, 218, 247),
    5: (224, 216, 115),
}
BACKGROUND = (31, 24, 20)
CARD = (46, 35, 28)
BORDER = (76, 63, 53)
TEXT = (244, 242, 234)
MUTED = (194, 180, 160)
GREEN = (157, 225, 97)
AMBER = (99, 204, 255)
RED = (141, 142, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
HEADER = 88


def write(canvas, value, x, y, *, scale=.62, color=TEXT, weight=1):
    cv2.putText(canvas, value, (x, y), FONT, scale, color, weight, cv2.LINE_AA)


def box_label(canvas, detection, audit, occupied):
    frame_h, frame_w = canvas.shape[:2]
    x0, y0, x1, y1 = map(int, (detection.xmin, detection.ymin, detection.xmax, detection.ymax))
    color = AMBER if audit and audit["review"] else PART_COLORS[detection.class_id]
    tag = PART_NAMES[detection.class_id]
    if audit and audit["review"]:
        tag += "  /  REVIEW"
    (text_w, text_h), _ = cv2.getTextSize(tag, FONT, .65, 2)
    tag_w, tag_h = text_w + 16, text_h + 12
    left = min(max(0, x0), frame_w - tag_w)
    candidates = [max(0, y0-tag_h-3), min(frame_h-tag_h, y1+3), min(frame_h-tag_h, y0+2)]
    for top in candidates:
        if all(left+tag_w <= x or left >= r or top+tag_h <= y or top >= b
               for x, y, r, b in occupied):
            break
    cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (left, top), (left+tag_w, top+tag_h), color, -1)
    write(canvas, tag, left+8, top+text_h+5, scale=.65, color=BACKGROUND, weight=2)
    occupied.append((left, top, left+tag_w, top+tag_h))


def render(frame, profile, result, expected, selected, model, status, latency, keys,
           *, offline=False, board=None, remove_board=False, checks="", calibrated=False,
           frame_missing=False):
    height, width = frame.shape[:2]
    panel = width + 16
    canvas = np.full((height+HEADER+56, width+416, 3), BACKGROUND, dtype=np.uint8)
    view = canvas[HEADER:HEADER+height, :width]
    view[:] = frame
    x0, y0, x1, y1 = profile.roi
    cv2.rectangle(view, (x0, y0), (x1-1, y1-1), GREEN, 2, cv2.LINE_AA)
    cv2.line(canvas, (0, HEADER-1), (canvas.shape[1], HEADER-1), BORDER, 1)
    write(canvas, "COMPONENT INSPECTION", 22, 34, scale=.88, weight=2)
    source = "OFFLINE PREVIEW" if offline else "LIVE CAMERA"
    if calibrated:
        source += "  /  BOARD VERIFIED"
    write(canvas, f"{source}    /    STEP {profile.step}  {profile.name}", 22, 65, color=GREEN, weight=2)
    write(canvas, model, panel+9, 34, scale=.67, weight=2)
    write(canvas, "1  Reference     4  Improved", panel+9, 65, color=MUTED)

    detections = (result.detections or []) if result else []
    measurements = (result.measurements or []) if result else []
    occupied = [(d.xmin, d.ymin, d.xmax, d.ymax) for d in detections]
    for i, detection in enumerate(detections):
        audit = measurements[i] if i < len(measurements) else None
        box_label(view, detection, audit, occupied)
    for item in getattr(result, "uncovered_foreground", ()):
        left, top, right, bottom = item["box"]
        cv2.rectangle(view, (left, top), (right, bottom), AMBER, 2)
        write(view, "UNMATCHED", left, max(16, top-5), color=AMBER, weight=2)

    ready = result is not None and result.status == "ok"
    counts = Counter(d.class_id for d in detections)
    if frame_missing:
        verdict, tone, line, details = "NO CAMERA FRAME", AMBER, status, ""
    elif board is not None:
        verdict, tone = "CHECK HEIGHT", AMBER
        line = "ENTER to confirm" if board["ready"] else "Place board flat in normal light"
        details = f'{board["markers"]} markers  /  P90 {board["p90"]:.0f}'
    elif remove_board:
        verdict, tone, line, details = "REMOVE BOARD", AMBER, "Clear the inspection area", ""
    elif not ready:
        verdict, tone, line, details = "WAITING", MUTED, status, ""
    else:
        verdict = "FAIL / REVIEW" if result.review_required else decide_label(counts, expected, counts[0])
        tone = {"PASS": GREEN, "FAIL": RED, "FAIL / REVIEW": AMBER}[verdict]
        line = {"PASS": "All counts match", "FAIL": "Check quantities or non-catalogue parts",
                "FAIL / REVIEW": "Verify the marked parts or contours"}[verdict]
        details = f"Inference {latency:.0f} ms"
    cv2.rectangle(canvas, (panel, 106), (canvas.shape[1]-17, 228), CARD, -1)
    write(canvas, verdict, panel+15, 151, scale=1.02, color=tone, weight=2)
    write(canvas, line, panel+15, 181, scale=.54)
    write(canvas, details, panel+15, 209, scale=.51, color=MUTED)

    write(canvas, "PART", panel+14, 273, color=MUTED)
    for value, offset in (("FOUND", 203), ("TARGET", 275), ("DIFF", 348)):
        write(canvas, value, panel+offset, 273, scale=.52, color=MUTED)
    for i, cid in enumerate((*TARGET_IDS, 0)):
        y = 311 + i*48
        cv2.rectangle(canvas, (panel, y-28), (canvas.shape[1]-17, y+10),
                      CARD if cid == selected else BACKGROUND, -1)
        cv2.circle(canvas, (panel+15, y-8), 5, PART_COLORS[cid], -1, cv2.LINE_AA)
        write(canvas, PART_NAMES[cid], panel+30, y, scale=.64, weight=2 if cid == selected else 1)
        got, want = counts[cid], expected.get(cid, 0)
        count_color = (GREEN if got == want else AMBER) if ready else MUTED
        write(canvas, str(got) if ready else "--", panel+220, y, color=count_color)
        write(canvas, str(want), panel+296, y)
        write(canvas, f"{got-want:+d}" if ready else "--", panel+347, y,
              color=count_color)

    if board is not None and board["plane_residual_mm"] is not None:
        accuracy = board["plane_residual_mm"]
        write(canvas, f"Board plane check  {accuracy:.2f} mm", panel+14, 600, color=MUTED)
        if board["focus_ratio"] is not None:
            write(canvas, f"Focus vs reference  {board['focus_ratio']:.0%}", panel+14, 633, color=MUTED)
    elif ready:
        write(canvas, checks, panel+14, 600, color=MUTED)
        if any(item["dimensions_mm"] or item["review"] for item in measurements):
            write(canvas, "DIMENSIONS (mm)", panel+14, 630, color=MUTED)
        fields = (("overall_length", "L"), ("head_width", "HW"), ("outer_diameter", "OD"))
        for i, item in enumerate(measurements[:8]):
            dims = item["dimensions_mm"]
            values = "   ".join(f"{label} {dims[key]:.2f}" for key, label in fields if key in dims)
            if item["review"]:
                values = "REVIEW"
            if values:
                cid = item["final_class_id"]
                write(canvas, PART_NAMES[cid], panel+14, 662+i*32, scale=.54, color=PART_COLORS[cid])
                write(canvas, values, panel+168, 662+i*32, scale=.51)
    write(canvas, keys, 22, HEADER+height+35, scale=.57, color=MUTED)
    return canvas
