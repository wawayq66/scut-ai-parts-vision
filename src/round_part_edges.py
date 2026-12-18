"""Fit washer and nut exteriors from calibrated image edges."""

import cv2
import numpy as np


def radial_edge_points(frame, box):
    left, top, right, bottom = box
    center = np.array([(left+right)/2, (top+bottom)/2])
    half_size = np.array([(right-left)/2, (bottom-top)/2])
    x, y = max(0, int(left)-8), max(0, int(top)-8)
    crop = frame[y:int(np.ceil(bottom))+8, x:int(np.ceil(right))+8]
    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0.65)
    angles = np.linspace(0, 2*np.pi, 72, endpoint=False)
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    fractions = np.linspace(0.72, 1.18, 32)
    locations = directions[:, None, :] * half_size * fractions[None, :, None] + center - [x, y]
    positions = locations.astype(np.float32)
    rays = cv2.remap(gray, positions[:, :, 0], positions[:, :, 1], cv2.INTER_LINEAR).astype(float)
    # Prefer a positive transition towards the background near the box rim.
    slopes = rays[:, 4:] - rays[:, :-4]
    near_rim = slopes - 15*np.abs(fractions[2:-2]-1)
    index = near_rim.argmax(axis=1)
    directions = np.arange(len(angles))
    resolved = slopes[directions, index] >= 9
    return positions[directions, index+2][resolved] + [x, y], center


def ellipse_error(points, ellipse):
    center, diameters, angle = ellipse
    a = np.deg2rad(angle)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    distance = np.linalg.norm((points-center) @ rotation / (np.array(diameters)/2), axis=1)
    return np.abs(distance-1)


def fit_outer_edge(frame, box, plane, washer):
    pixels, center_px = radial_edge_points(frame, box)
    if len(pixels) < 45 or not plane.covers(pixels):
        return {"status": "review", "note": "too few calibrated outer edge points"}
    points = plane.points(pixels)
    if washer:
        initial = cv2.fitEllipse(points.astype(np.float32))
        inliers = ellipse_error(points, initial) < 0.12
        if np.count_nonzero(inliers) < 40:
            return {"status": "review", "note": "elliptical outer edge not resolved"}
        ellipse = cv2.fitEllipse(points[inliers].astype(np.float32))
        axes = ellipse[1]
        estimate = float(np.mean(axes))
        residual = float(np.quantile(ellipse_error(points, ellipse), .8)*estimate/2)
        shape_ok = min(axes)/max(axes) >= 0.85 and residual <= 0.30
    else:
        # For a regular hexagon the maximum projection on any of its six
        # outward normals is its radius across the flats, for every edge point.
        centered = points - plane.points([center_px])[0]
        angles = np.deg2rad(np.arange(60)[:, None] + np.arange(0, 360, 60)[None, :])
        normals = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        radii = np.max(np.einsum("pd,ksd->kps", centered, normals), axis=-1)
        centers = np.median(radii, axis=1)
        errors = np.abs(radii - centers[:, None])
        best = int(np.argmin(np.quantile(errors, .75, axis=1)))
        estimate, residual = float(2*centers[best]), float(np.quantile(errors[best], .8))
        shape_ok = residual <= 0.40
    return {"status": "ok" if shape_ok else "review", "estimate_mm": round(estimate, 3),
            "note": "" if shape_ok else "outer edge fit residual or shape outside development bounds",
            "fit_residual_p80_mm": round(residual, 3), "edge_points": len(pixels)}


