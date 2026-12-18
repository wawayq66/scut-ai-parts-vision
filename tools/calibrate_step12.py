"""Interactive step-12 recalibration with a larger board-outline coverage region."""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from src.camera import open_camera
from src.stage3_bench import BoardCheck, BOARD_PATH

board = json.loads(BOARD_PATH.read_bytes())
checker = BoardCheck({})
root = Path("calib/step12")
root.mkdir(exist_ok=True)


def board_outline_px(H):
    width, height = board["board_mm"]
    outline = np.array([[0, 0], [width, 0], [width, height], [0, height]],
                       dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(outline, np.linalg.inv(H))[:, 0].astype(np.float32)


def inset_polygon(poly, margin):
    """Move every edge inward by margin and return the new corner points."""
    n = len(poly)
    centroid = poly.mean(axis=0)
    lines = []
    for i in range(n):
        p0, p1 = poly[i], poly[(i + 1) % n]
        edge = p1 - p0
        normal = np.array([-edge[1], edge[0]], dtype=np.float32)
        normal /= np.linalg.norm(normal)
        if np.dot(centroid - p0, normal) < 0:
            normal = -normal
        lines.append((p0 + normal * margin, p1 + normal * margin))
    result = []
    for i in range(n):
        (a0, a1), (b0, b1) = lines[(i - 1) % n], lines[i]
        d1, d2 = a1 - a0, b1 - b0
        matrix = np.array([d1, -d2], dtype=np.float64).T
        t = np.linalg.solve(matrix, (b0 - a0).astype(np.float64))
        result.append(a0 + t[0] * d1)
    return np.array(result, dtype=np.float32)


def vertical_range(poly, x):
    ys = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (a[0] - x) * (b[0] - x) <= 0 and a[0] != b[0]:
            t = (x - a[0]) / (b[0] - a[0])
            ys.append(a[1] + t * (b[1] - a[1]))
    return (min(ys), max(ys)) if ys else (None, None)


def largest_axis_aligned_roi(poly, margin=12):
    """Largest integer axis-aligned rectangle inside the inset board outline."""
    inset = inset_polygon(poly, margin)
    x0, x1 = int(np.ceil(inset[:, 0].min())), int(np.floor(inset[:, 0].max()))
    xs = list(range(x0, x1 + 1))
    tops, bottoms = [], []
    for x in xs:
        top, bottom = vertical_range(inset, x)
        tops.append(top)
        bottoms.append(bottom)
    best_area, best = 0, None
    for i, left in enumerate(xs):
        if tops[i] is None:
            continue
        top, bottom = tops[i], bottoms[i]
        for j in range(i, len(xs)):
            if tops[j] is None:
                continue
            top = max(top, tops[j])
            bottom = min(bottom, bottoms[j])
            if bottom - top < 1:
                continue
            area = (xs[j] - xs[i] + 1) * (bottom - top)
            if area > best_area:
                best_area = area
                best = [int(left), int(np.ceil(top)), int(xs[j]) + 1, int(np.floor(bottom)) + 1]
    return best


def solve(frame):
    m, f = checker.read_markers(frame)
    p = np.percentile(cv2.cvtColor(frame[300:750, 400:880], cv2.COLOR_BGR2GRAY), 90)
    msg = f"Step 12   markers {len(m)}/9   P90 {p:.0f}   focus {f or 0:.3f}"
    if len(m) != 9 or not f:
        return msg, None

    def pts(ids):
        return np.vstack([m[i] for i in ids]), np.vstack([checker.world[i] for i in ids])

    a, b = pts(board["fit_ids"])
    H, _ = cv2.findHomography(a, b)
    u, v = pts(board["check_ids"])

    def err(x, y):
        return float(np.linalg.norm(
            cv2.perspectiveTransform(x[:, None, :], H)[:, 0] - y, axis=1).max())

    check_error = err(u, v)
    fit_error = err(a, b)
    hull = cv2.convexHull(a).reshape(-1, 2)
    coverage = board_outline_px(H)
    roi = largest_axis_aligned_roi(coverage)
    if roi is None:
        return msg + "  Align board", None
    x, y, r, t = roi
    msg += f"   check {check_error:.2f} mm   ROI {x},{y},{r},{t}"
    if p < 180 or max(check_error, fit_error) > 1 or r - x < 300 or t - y < 200:
        return msg, None
    return msg, (H, hull, coverage, roi, check_error)


def main():
    cam = open_camera("genicam", exposure_us=1900, gain_db=0)
    n = 0
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                if cv2.waitKey(10) == 27:
                    break
                continue
            msg, res = solve(frame)
            view = frame.copy()
            n = n + 1 if res else 0
            if res:
                H, hull, coverage, roi, check_error = res
                cv2.polylines(view, [np.rint(coverage).astype(np.int32)], True, (255, 160, 0), 2)
                cv2.rectangle(view, tuple(roi[:2]), tuple(roi[2:]), (0, 255, 0), 2)
            if n % 15 == 0 and time.monotonic() % 2 < 0.12:
                print(msg, flush=True)
            cv2.rectangle(view, (0, 0), (1280, 84), (0, 0, 0), -1)
            for i, line in enumerate([
                    msg,
                    "Focus manually, then ENTER to save" if n >= 5 else
                    "Normal light / center board / align all 9 markers / Q quit"]):
                cv2.putText(view, line, (16, 32 + 36 * i), 0, .83, (30, 255, 255), 2)
            cv2.imshow("Step 12 calibration", cv2.resize(view, (1000, 800)))
            key = cv2.waitKey(15) & 255
            if key in (27, 113, 81):
                break
            if n >= 5 and key in (10, 13):
                folder = root / time.strftime("%Y%m%d_%H%M%S")
                folder.mkdir()
                img = folder / "board.png"
                assert cv2.imwrite(str(img), frame)
                cal = folder / "plane.json"
                cal.write_text(json.dumps(dict(
                    conditions=dict(step=12, light="L1"),
                    image=str(img.as_posix()),
                    image_size=[1280, 1024],
                    board_layout="calib/aruco_board_h0.json",
                    dictionary=board["dictionary"],
                    homography_px_to_mm=H.tolist(),
                    fit_region_hull_px=hull.tolist(),
                    coverage_region_px=coverage.tolist(),
                    coverage_region_mm=[[0, 0], [board["board_mm"][0], 0],
                                        [board["board_mm"][0], board["board_mm"][1]],
                                        [0, board["board_mm"][1]]],
                    printed_spans_mm=[140, 100],
                    check_max_mm=check_error,
                    recommended_roi_xyxy_px=roi,
                ), indent=2), encoding="utf-8")
                data = json.loads(Path("calib/stage3_bench_field/height_profiles.json").read_bytes())
                data["profiles"].append(dict(
                    mechanical_step=12, rig_setting="H12", roi_xyxy_px=roi,
                    image=img.as_posix(), calibration=cal.as_posix()))
                (root / "profiles.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
                print("Saved", msg, roi, flush=True)
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
