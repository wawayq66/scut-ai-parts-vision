"""Measure the visible silhouette inside a detector box in calibrated millimetres."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Measurement:
    status: str
    dimensions: dict[str, float] = field(default_factory=dict)
    spread_mm: dict[str, float] = field(default_factory=dict)
    note: str = ""


class Unmeasurable(ValueError):
    pass


def cross_sections(outline, axis):
    normal = np.array([-axis[1], axis[0]])
    u, v = outline @ axis, outline @ normal
    lo, hi = float(u.min()), float(u.max())
    length = hi - lo
    if length < 4:
        raise Unmeasurable("screw outline too short")
    step = length / 120
    sections = np.linspace(lo + step / 2, hi - step / 2, 120)
    next_u, next_v = np.roll(u, -1), np.roll(v, -1)
    valid = (u[:, None] > sections) != (next_u[:, None] > sections)
    iu, ix = np.nonzero(valid)
    crossings = v[iu] + (sections[ix] - u[iu]) * (next_v[iu] - v[iu]) / (next_u[iu] - u[iu])
    lower, upper = np.full(120, np.inf), np.full(120, -np.inf)
    np.minimum.at(lower, ix, crossings)
    np.maximum.at(upper, ix, crossings)
    if not np.isfinite(upper - lower).all():
        raise Unmeasurable("fragmented screw outline")
    return length, step, sections, lower, upper


def screw_dimensions(outline):
    rect = cv2.boxPoints(cv2.minAreaRect(outline.astype(np.float32)))
    edges = np.roll(rect, -1, axis=0) - rect
    axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    axis /= np.linalg.norm(axis)
    _, _, sections, lower, upper = cross_sections(outline, axis)
    # Refine the box axis using the middle of the shaft. Bevels at the tip
    # and the wider head can otherwise tilt the fitted bounding rectangle.
    central = slice(47, 74)
    slope = np.polyfit(sections[central], (upper[central] + lower[central]) / 2, 1)[0]
    if abs(slope) > 0.18:
        raise Unmeasurable("shaft axis unstable")
    axis = (axis + slope * np.array([-axis[1], axis[0]])) / np.hypot(1, slope)
    length, step, _, lower, upper = cross_sections(outline, axis)
    widths = upper - lower
    # Compare the width near both ends; orient the profile head first.
    if np.percentile(widths[-30:], 85) > np.percentile(widths[:30], 85):
        widths = widths[::-1].copy()
    widths = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(widths, 2, mode="edge"), 5), axis=1)
    shaft = float(np.percentile(widths[47:101], 75))
    head = float(np.percentile(widths[:38], 90))
    if shaft < 1.5 or head < 1.23 * shaft or head > 3.0 * shaft:
        raise Unmeasurable("head and shaft not separable")
    boundary_width = shaft + 0.48 * (head - shaft)
    broad = np.flatnonzero(widths[:48] > boundary_width)
    if len(broad) < 4 or broad[0] > 14 or broad[-1] >= 46 or len(broad) < 0.8 * (broad[-1] - broad[0] + 1):
        raise Unmeasurable("shoulder not unique")
    end_head = broad[-1]
    fraction = (widths[end_head] - boundary_width) / (widths[end_head] - widths[end_head + 1])
    shoulder = (float(end_head) + 0.5 + fraction) * step
    if np.percentile(widths[broad[-1] + 5:108], 90) > 1.2 * shaft:
        raise Unmeasurable("shaft width inconsistent")
    return {
        "head_length": shoulder,
        "head_width": head,
        "shank_length": length - shoulder,
        "shank_diameter": shaft,
        "overall_length": length,
    }


def ring_dimensions(outline, hole, class_id):
    if hole is None or len(hole) < 5 or len(outline) < 5:
        raise Unmeasurable("central hole not resolved")
    (ix, iy), inner, _ = cv2.fitEllipse(hole.astype(np.float32))
    (ox, oy), outer, _ = cv2.fitEllipse(outline.astype(np.float32))
    if (min(outer + inner) <= 0 or min(inner) / max(inner) < 0.72
            or np.hypot(ix - ox, iy - oy) > 0.10 * max(outer)
            or not 0.2 < np.mean(inner) / np.mean(outer) < 0.78):
        raise Unmeasurable("hole not circular and centred")
    if class_id == 4:
        hull = cv2.convexHull(outline.astype(np.float32))
        perimeter = cv2.arcLength(hull, True)
        polygon = cv2.approxPolyDP(hull, 0.027 * perimeter, True)
        if len(polygon) != 6:
            raise Unmeasurable("six nut sides not resolved")
        return {"across_flats": min(cv2.minAreaRect(hull)[1])}
    if min(outer) / max(outer) < 0.91:
        raise Unmeasurable("washer outline not circular")
    return {"outer_diameter": float(np.mean(outer)), "inner_diameter": float(np.mean(inner))}


def measure_part(image, det, plane) -> Measurement:
    if det.class_id == 0:
        return Measurement("not_applicable", note="unknown part family")
    h, w = image.shape[:2]
    pad = max(8, round(max(det.xmax - det.xmin, det.ymax - det.ymin) * 0.13))
    x0, y0 = max(0, int(det.xmin) - pad), max(0, int(det.ymin) - pad)
    x1, y1 = min(w, int(det.xmax) + pad + 1), min(h, int(det.ymax) + pad + 1)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return Measurement("review", note="box too small")
    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    background = np.percentile(gray, 85)
    if background - threshold < 16:
        return Measurement("review", note="low silhouette contrast")
    threshold = min(background - 17, threshold)
    centre = ((det.xmin + det.xmax) * 0.5 - x0, (det.ymin + det.ymax) * 0.5 - y0)
    offset = np.array([x0, y0])
    samples = []
    try:
        for delta in (-8, 0, 8):
            mask = np.uint8(gray <= threshold + delta) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            if hierarchy is None:
                raise Unmeasurable("silhouette not found")
            hierarchy = hierarchy[0]
            candidates = [i for i, c in enumerate(contours) if hierarchy[i, 3] == -1
                          and cv2.contourArea(c) >= 30 and cv2.pointPolygonTest(c, centre, True) >= -4]
            if len(candidates) != 1:
                raise Unmeasurable("no unique contour near box centre")
            i = candidates[0]
            x, y, bw, bh = cv2.boundingRect(contours[i])
            if x == 0 or y == 0 or x + bw == gray.shape[1] or y + bh == gray.shape[0]:
                raise Unmeasurable("contour meets crop boundary")
            pixels = contours[i][:, 0] + offset
            if not plane.covers(pixels):
                raise Unmeasurable("outside calibrated area")
            outline = plane.points(pixels)
            if det.class_id in (1, 2, 3):
                samples.append(screw_dimensions(outline))
            else:
                holes = [c for j, c in enumerate(contours)
                         if hierarchy[j, 3] == i and cv2.contourArea(c) >= 16]
                largest = max(holes, key=cv2.contourArea) if holes else None
                if largest is not None and sum(cv2.contourArea(c) for c in holes) > 1.3 * cv2.contourArea(largest):
                    raise Unmeasurable("several competing holes")
                hole = plane.points(largest[:, 0] + offset) if largest is not None else None
                samples.append(ring_dimensions(outline, hole, det.class_id))
    except Unmeasurable as exc:
        return Measurement("review", note=str(exc))
    spread = {key: round(float(np.ptp([s[key] for s in samples])), 3) for key in samples[1]}
    if any(value > (0.35 if key in ("shank_diameter", "across_flats", "outer_diameter", "inner_diameter")
                    else 0.65) for key, value in spread.items()):
        return Measurement("review", spread_mm=spread, note="unstable silhouette across thresholds")
    return Measurement("ok", {key: round(value, 3) for key, value in samples[1].items()}, spread)


def measure_edges(image, box, plane):
    left, top, right, bottom = box
    if not plane.covers([(left, top), (right, top), (right, bottom), (left, bottom)]):
        return Measurement("review", note="box outside calibrated area")

    x, y = int(left), int(top)
    crop = image[y:int(np.ceil(bottom)) + 1, x:int(np.ceil(right)) + 1]
    if min(crop.shape[:2]) < 12:
        return Measurement("review", note="box too small")
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.65)
    edges = cv2.Canny(smooth, 32, 85, L2gradient=True)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 13, minLineLength=16, maxLineGap=4)
    if lines is None:
        return Measurement("review", note="shaft edges not resolved")

    # Parallel shaft edges vote for the length axis in millimetres.
    ends = plane.points(lines.reshape(-1, 2) + [x, y]).reshape(-1, 2, 2)
    segments = ends[:, 1] - ends[:, 0]
    weights = np.linalg.norm(segments, axis=1) ** 1.4
    angles = np.arctan2(segments[:, 1], segments[:, 0])
    parallel = np.abs(np.sin(angles[:, None] - angles[None, :])) < 0.13
    selected = parallel[np.argmax(parallel @ weights)]
    if selected.sum() < 2:
        return Measurement("review", note="shaft direction lacks parallel support")
    angle = np.angle(np.sum(weights[selected] * np.exp(2j * angles[selected]))) / 2
    axis = np.array([np.cos(angle), np.sin(angle)])
    normal = np.array([-axis[1], axis[0]])

    gradient = cv2.magnitude(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
    ys, xs = np.where((edges > 0) & (gradient > 90))
    if xs.size < 20:
        return Measurement("review", note="too few strong outline pixels")
    points = plane.points(np.column_stack([xs, ys]) + [x, y])
    along, across = points @ axis, points @ normal
    start, end = np.quantile(along, [0.005, 0.995])
    length = end - start
    if length <= 4:
        return Measurement("review", note="insufficient extent along shaft")

    along = (along - start) / length
    widths = []
    for position in (along, 1 - along):
        for low, high in ((0.015, 0.23), (0.03, 0.28), (0.04, 0.34), (0.10, 0.35)):
            band = across[(position >= low) & (position < high)]
            if band.size >= 10:
                widths.append(float(np.ptp(np.quantile(band, [0.015, 0.985]))))
    if not widths:
        return Measurement("review", note="head edges not resolved")
    return Measurement("ok", {"head_width": round(max(widths), 3), "overall_length": round(float(length), 3)})


def verify_size(class_id, measurement, catalog, error_mm):
    """Classify measurement intervals against catalogue tolerance bands."""
    if class_id == 0:
        return 0, False
    if measurement.status != "ok":
        return class_id, True
    inspection = catalog["inspection"]
    candidates = (1, 2, 3) if class_id in (1, 2, 3) else (class_id,)
    fields = {
        1: (("shank_length", "nominal_length_mm", "length_tolerance_mm"),
            ("shank_diameter", "nominal_diameter_mm", "diameter_tolerance_mm")),
        4: (("across_flats", "nominal_width_across_flats_mm", "nut_width_tolerance_mm"),),
        5: (("outer_diameter", "nominal_od_mm", "washer_od_tolerance_mm"),),
    }
    possible, confirmed = [], []
    for candidate in candidates:
        spec = catalog["_classes_by_id"][candidate]
        checks = []
        for key, nominal_key, tol_key in fields.get(candidate, fields[1]):
            distance = abs(measurement.dimensions[key] - spec[nominal_key])
            tolerance = inspection[tol_key]
            uncertainty = max(error_mm, measurement.spread_mm[key] / 2)
            checks.append((distance - uncertainty <= tolerance, distance + uncertainty <= tolerance))
        if all(check[0] for check in checks):
            possible.append(candidate)
        if all(check[1] for check in checks):
            confirmed.append(candidate)
    if not possible:
        return 0, False
    if len(possible) == 1 and confirmed == possible:
        return confirmed[0], False
    return class_id, True
