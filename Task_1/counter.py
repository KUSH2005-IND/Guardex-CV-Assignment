
"""
Real-time conveyor belt counter and speed estimator using classical OpenCV.
Outputs live object count, per-object speed (cm/s), and independent belt speed (cm/s).
"""

import argparse
import json
import sys
from collections import deque
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

PREVIEW_WIN = "Objects on belt"
MASK_WIN = "Foreground mask"
KERNEL_3X3 = np.ones((3, 3), dtype=np.uint8)

# Down-weight L* so cast shadows on the paper don't trigger false detections
LAB_WEIGHTS = np.array([0.45, 1.0, 1.0], dtype=np.float32)

# Peak-finding params for splitting touching objects (tuned for 640x480)
PEAK_WIN = 35
MIN_SEED_RADIUS = 8.0


def push_history(hist, t, pos):
    # Reset if tracking dropped for >0.25s; keep a 0.40s rolling window for velocity fit
    if hist and t - hist[-1][0] > 0.25:
        hist.clear()
    hist.append((t, pos))
    while t - hist[0][0] > 0.40:
        hist.popleft()


def estimate_speed(hist):
    if len(hist) < 3 or hist[-1][0] - hist[0][0] < 0.15:
        return None
    ts, xs = np.asarray(hist, dtype=np.float64).T
    ts -= ts.mean()
    vel = abs(float(ts @ (xs - xs.mean()) / (ts @ ts)))
    # Clamp sub-pixel jitter to 0 when stopped
    return 0.0 if vel < 0.6 else vel


def format_speed(speed):
    return "--" if speed is None else f"{speed:.1f} cm/s"


class Track:
    def __init__(self, pos):
        self.pos = pos
        self.min_x = np.inf
        self.max_x = -np.inf
        self.counted = False
        self.missed = 0
        self.hist = deque()


class CrossingCounter:
    def __init__(self, line_cm):
        self.line_cm = line_cm
        self.reset()

    def reset(self):
        self.tracks = {}
        self.next_id = 1
        self.total = 0
        self.belt_travel_cm = 0.0
        self.recent_counts = []  # (timestamp, belt_travel_cm, y_cm)

    def _is_duplicate(self, y_cm, t):
        # Prevent double-counting the same lateral lane (+/-2.5 cm) within 3.5 cm of belt travel
        self.recent_counts = [
            item for item in self.recent_counts
            if (t is None or t - item[0] < 1.5) and (self.belt_travel_cm - item[1] < 3.5)
        ]
        return any(abs(y_cm - prev_y) < 2.5 for _, _, prev_y in self.recent_counts)

    def update(self, pts, t=None, belt_step_cm=0.0):
        self.belt_travel_cm += abs(belt_step_cm)

        # Predict track positions forward using belt step, then greedily match closest pairs
        pairs = []
        for tid, tr in self.tracks.items():
            pred = tr.pos + np.array([belt_step_cm * (1 + tr.missed), 0.0], dtype=np.float32)
            for idx, pt in enumerate(pts):
                d = float(np.linalg.norm(pt - pred))
                if d <= 2.5 + 0.35 * tr.missed:
                    pairs.append((d, tid, idx))

        assigned = {}
        matched_tids = set()
        for _, tid, idx in sorted(pairs):
            if idx not in assigned and tid not in matched_tids:
                assigned[idx] = tid
                matched_tids.add(tid)

        for tid in list(self.tracks):
            if tid not in matched_tids:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > 15:
                    del self.tracks[tid]

        active_ids = []
        for idx, pt in enumerate(pts):
            tid = assigned.get(idx)
            if tid is None:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = Track(pt)

            tr = self.tracks[tid]
            tr.pos = pt
            tr.missed = 0
            x_cm = float(pt[0])
            tr.min_x = min(tr.min_x, x_cm)
            tr.max_x = max(tr.max_x, x_cm)
            if t is not None:
                push_history(tr.hist, t, x_cm)

            # Count once a track spans both sides of the +/-0.8 cm hysteresis band around the line
            if tr.min_x < self.line_cm - 0.8 and tr.max_x > self.line_cm + 0.8 and not tr.counted:
                tr.counted = True
                if not self._is_duplicate(float(pt[1]), t):
                    self.total += 1
                    self.recent_counts.append((t or 0.0, self.belt_travel_cm, float(pt[1])))
            active_ids.append(tid)

        return active_ids


class BeltSpeed:
    def __init__(self):
        self.prev_pts = np.empty((0, 2))
        self.last_t = None
        self.dist_cm = 0.0
        self.last_step = 0.0
        self.hist = deque()

    def update(self, pts, t):
        prev_pts, last_t = self.prev_pts, self.last_t
        self.prev_pts, self.last_t = pts, t

        pairs = []
        if last_t is not None and 0 < t - last_t <= 0.25:
            max_step = min(2.5, 0.3 + 55 * (t - last_t))
            for i, p0 in enumerate(prev_pts):
                for j, p1 in enumerate(pts):
                    dx, dy = p1 - p0
                    if abs(dx) <= max_step and abs(dy) <= 0.75:
                        pairs.append((abs(dx) + abs(dy), i, j, dx))

        used_i, used_j = set(), set()
        steps = []
        for _, i, j, dx in sorted(pairs):
            if i not in used_i and j not in used_j:
                used_i.add(i)
                used_j.add(j)
                steps.append(dx)

        if steps:
            self.last_step = float(np.median(steps))
            self.dist_cm += self.last_step
            push_history(self.hist, t, self.dist_cm)
        else:
            self.last_step = 0.0
            self.hist.clear()
            self.dist_cm = 0.0
            if len(pts):
                push_history(self.hist, t, self.dist_cm)

        return estimate_speed(self.hist)


def find_pinholes(lab, samples, marker_lane):
    # Pinholes are small dark spots surrounded by belt paper inside the right-edge lane
    dark_thresh = min(s[0] for s in samples) - 20
    dark_mask = ((lab[:, :, 0] < dark_thresh) & (marker_lane != 0)).astype(np.uint8)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)

    pts = []
    for i in range(1, n_labels):
        x, y, w, h, area = map(int, stats[i])
        if not (3 <= area <= 140 and 2 <= w <= 15 and 2 <= h <= 15):
            continue
        y0, y1 = max(0, y - 3), y + h + 3
        x0, x1 = max(0, x - 3), x + w + 3
        ring = labels[y0:y1, x0:x1] != i
        patch = lab[y0:y1, x0:x1][ring]
        if len(patch) == 0:
            continue

        is_paper = np.zeros(len(patch), dtype=bool)
        for s in samples:
            is_paper |= np.sum(((patch - s) * LAB_WEIGHTS) ** 2, axis=1) < 24 ** 2
        if np.mean(is_paper) >= 0.60:
            pts.append(centroids[i])

    return np.asarray(pts, dtype=np.float32).reshape(-1, 2)


def warp_points(pts, H):
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return cv2.perspectiveTransform(np.asarray([pts], dtype=np.float32), H)[0]


def get_contact_points(boxes, img_to_belt):
    # Use bottom-center of each bbox as the belt contact point
    bases = [(x + (w - 1) / 2, y + h - 1) for x, y, w, h in boxes]
    return warp_points(bases, img_to_belt)


def build_belt_masks(cfg, frame_shape):
    cal = cfg["calibration"]
    if list(frame_shape[:2][::-1]) != cal["image_size_px"]:
        raise ValueError("Frame resolution differs from calibration. Use the same camera and resolution.")

    belt_to_img = np.linalg.inv(np.asarray(cal["image_to_belt_homography"], dtype=np.float64))
    _, (length, _), (_, width), _ = cal["belt_plane_points_cm"]

    def to_px(pts):
        warped = cv2.perspectiveTransform(np.asarray([pts], dtype=np.float32), belt_to_img)[0]
        return np.rint(warped).astype(np.int32)

    margin = min(0.6, length / 10, width / 10)
    corners = to_px([
        (margin, margin),
        (length - margin, margin),
        (length - margin, width - margin),
        (margin, width - margin),
    ])
    lane = np.zeros(frame_shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(lane, corners, 255)
    border = cv2.subtract(lane, cv2.erode(lane, KERNEL_3X3, iterations=2))

    line_x = cfg["count_line_x_cm"]
    count_line = to_px([(line_x, margin), (line_x, width - margin)])
    return lane, border, corners, count_line


def estimate_light_shift(lab, lane, samples):
    # Estimate L* brightness drift using lane pixels whose (a*, b*) chroma still matches the belt
    px = lab[lane != 0]
    if not samples or len(px) < 200:
        return 0.0

    best_chroma_d2 = np.full(len(px), np.inf, dtype=np.float32)
    ref_L = np.zeros(len(px), dtype=np.float32)
    for s in samples:
        diff_ab = px[:, 1:] - s[1:]
        d2 = np.sum(diff_ab * diff_ab, axis=1)
        closer = d2 < best_chroma_d2
        best_chroma_d2[closer] = d2[closer]
        ref_L[closer] = s[0]

    valid = best_chroma_d2 < 12 ** 2
    if np.count_nonzero(valid) < 0.15 * len(px):
        return 0.0
    shift = np.median(px[valid, 0] - ref_L[valid])
    return float(np.clip(shift, -90, 90))


def split_touching_blob(comp, crease_patch, min_area):
    # Carve dark contact seams out of the distance transform so touching items of different sizes keep separate peaks
    dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
    dist = np.maximum(0.0, dist - 0.65 * crease_patch).astype(np.float32)
    dist = cv2.GaussianBlur(dist, (5, 5), 0)

    local_max = dist == cv2.dilate(dist, np.ones((PEAK_WIN, PEAK_WIN), np.uint8))
    seeds_mask = ((comp > 0) & local_max & (dist >= MIN_SEED_RADIUS)).astype(np.uint8)
    seeds_mask = cv2.dilate(seeds_mask, KERNEL_3X3)
    n_seeds, seeds = cv2.connectedComponents(seeds_mask)
    if n_seeds <= 2:
        return [cv2.boundingRect(comp)]

    ys, xs = np.nonzero(comp)
    best_cost = np.full(len(xs), np.inf)
    owner = np.zeros(len(xs), dtype=np.int32)
    for sid in range(1, n_seeds):
        sy, sx = np.nonzero(seeds == sid)
        r = dist[sy, sx].max()
        cost = (xs - sx.mean()) ** 2 + (ys - sy.mean()) ** 2 - r ** 2
        closer = cost < best_cost
        best_cost[closer] = cost[closer]
        owner[closer] = sid

    boxes = []
    for sid in range(1, n_seeds):
        reg = owner == sid
        if np.count_nonzero(reg) >= min_area:
            x0, x1 = int(xs[reg].min()), int(xs[reg].max())
            y0, y1 = int(ys[reg].min()), int(ys[reg].max())
            if min(x1 - x0 + 1, y1 - y0 + 1) >= 10:
                boxes.append((x0, y0, x1 - x0 + 1, y1 - y0 + 1))

    return boxes if len(boxes) > 1 else [cv2.boundingRect(comp)]


def detect_objects(lab, samples, lane, border, thresh, min_area, split_touching=False):
    min_d2 = np.full(lane.shape, np.inf, dtype=np.float32)
    for s in samples:
        diff = (lab - s) * LAB_WEIGHTS
        min_d2 = np.minimum(min_d2, np.sum(diff * diff, axis=2))

    mask = ((min_d2 > thresh ** 2) & (lane != 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL_3X3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL_3X3)
    mask = cv2.bitwise_and(mask, lane)

    crease = None
    if split_touching:
        bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        crease = cv2.morphologyEx(lab[:, :, 0], cv2.MORPH_BLACKHAT, bh_kernel)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    lane_area = cv2.countNonZero(lane)
    max_obj_area = lane_area * 0.35
    max_cluster_area = lane_area * 0.75 if split_touching else max_obj_area
    border_bool = border != 0

    boxes = []
    for i in range(1, n_labels):
        x, y, w, h, area = map(int, stats[i])
        if not (min_area <= area <= max_cluster_area and min(w, h) >= 10):
            continue

        comp = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        if split_touching:
            sub_boxes = [
                (x + bx, y + by, bw, bh)
                for bx, by, bw, bh in split_touching_blob(comp, crease[y:y + h, x:x + w], min_area)
            ]
        else:
            sub_boxes = [(x, y, w, h)]

        for bx, by, bw, bh in sub_boxes:
            fg = mask[by:by + bh, bx:bx + bw] != 0
            fg_area = int(np.count_nonzero(fg))
            # Allow objects crossing top/bottom entry edges, but reject wide border floods (table/hand)
            border_hits = int(np.count_nonzero(fg & border_bool[by:by + bh, bx:bx + bw]))
            if min_area <= fg_area <= max_obj_area and border_hits <= 45:
                boxes.append((bx, by, bw, bh))

    return mask, boxes


def main():
    parser = argparse.ArgumentParser(description="Inspect object detections on the calibrated conveyor.")
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--config", type=Path, default=root / "config" / "setup.json")
    parser.add_argument("--video", type=Path, help="Replay a clip recorded from the calibrated view")
    parser.add_argument("--threshold", type=float, default=19, help="Minimum weighted Lab distance")
    parser.add_argument("--min-area", type=int, default=260, help="Minimum candidate area in pixels")
    parser.add_argument("--track", action="store_true", help="Track IDs and count crossings")
    parser.add_argument("--speeds", action="store_true", help="Show the count plus object and belt speeds")
    parser.add_argument("--adaptive-light", action="store_true", help="Compensate for changes in paper brightness")
    parser.add_argument("--split-touching", action="store_true", help="Try separating touching objects")
    args = parser.parse_args()

    if not np.isfinite(args.threshold) or args.threshold <= 0 or args.min_area <= 0:
        parser.error("Threshold and minimum area must be positive.")
    try:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        parser.error(f"Could not load {args.config}: {err}")

    cam_cfg = cfg["camera"]
    if args.video:
        cap = cv2.VideoCapture(str(args.video))
    else:
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(cam_cfg["index"], backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg["requested_width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg["requested_height"])

    samples = []
    lab = None
    lane = None
    marker_lane = None
    marker_pts_ui = []
    picking_markers = False

    def on_mouse(event, x, y, _flags, _param):
        nonlocal marker_lane, picking_markers
        if event != cv2.EVENT_LBUTTONDOWN or lab is None:
            return
        if not (0 <= y < lane.shape[0] and 0 <= x < lane.shape[1]):
            return
        if picking_markers:
            if marker_pts_ui and np.hypot(x - marker_pts_ui[0][0], y - marker_pts_ui[0][1]) < 30:
                return
            marker_pts_ui.append((x, y))
            if len(marker_pts_ui) == 2:
                marker_lane = np.zeros_like(lane)
                cv2.line(marker_lane, *marker_pts_ui, 255, 20)
                picking_markers = False
            return
        if lane[y, x] == 0:
            return
        patch = lab[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
        samples.append(np.median(patch.reshape(-1, 3), axis=0).astype(np.float32))

    try:
        ret, frame = cap.read()
        now = perf_counter()
        if not ret:
            raise SystemExit("No frame received. Close any other webcam preview or check the video path.")
        try:
            lane, border, corners, count_line = build_belt_masks(cfg, frame.shape)
        except ValueError as err:
            raise SystemExit(str(err)) from err

        for win in (PREVIEW_WIN, MASK_WIN):
            cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(PREVIEW_WIN, on_mouse)

        paused = bool(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS) if args.video and args.speeds else None
        if args.video and args.speeds and (not np.isfinite(fps) or fps <= 0):
            raise SystemExit("This video does not report a valid frame rate for speed measurement.")

        counter = CrossingCounter(cfg["count_line_x_cm"]) if (args.track or args.speeds) else None
        belt = BeltSpeed() if args.speeds else None
        img_to_belt = np.asarray(cfg["calibration"]["image_to_belt_homography"], dtype=np.float64)

        frame_idx = 0
        last_tracked_idx = -1
        tracked_boxes = []
        track_ids = []
        pinhole_pts = []
        belt_speed = None

        while True:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
            vis = frame.copy()
            t = frame_idx / fps if fps else now

            cv2.polylines(vis, [corners], True, (255, 255, 0), 1)
            cv2.line(vis, tuple(count_line[0]), tuple(count_line[1]), (0, 255, 255), 2)

            if samples:
                det_lab = lab
                if args.adaptive_light:
                    det_lab = lab.copy()
                    det_lab[:, :, 0] -= estimate_light_shift(lab, lane, samples)

                mask, boxes = detect_objects(
                    det_lab, samples, lane, border, args.threshold, args.min_area,
                    split_touching=args.split_touching,
                )

                if counter is not None and last_tracked_idx != frame_idx:
                    belt_step = 0.0
                    if belt is not None and marker_lane is not None:
                        pinhole_pts = find_pinholes(det_lab, samples, marker_lane)
                        belt_speed = belt.update(warp_points(pinhole_pts, img_to_belt), t)
                        belt_step = belt.last_step

                    track_ids = counter.update(
                        get_contact_points(boxes, img_to_belt),
                        t if args.speeds else None,
                        belt_step_cm=belt_step,
                    )
                    tracked_boxes = boxes
                    last_tracked_idx = frame_idx

                show_boxes = tracked_boxes if counter is not None else boxes
                for i, (x, y, w, h) in enumerate(show_boxes):
                    counted = counter.tracks[track_ids[i]].counted if counter is not None else False
                    box_col = (255, 180, 0) if counted else (0, 220, 0)
                    cv2.rectangle(vis, (x, y), (x + w - 1, y + h - 1), box_col, 2)

                    if counter is not None:
                        tid = track_ids[i]
                        lbl = f"ID {tid}"
                        if args.speeds:
                            lbl += f" | {format_speed(estimate_speed(counter.tracks[tid].hist))}"
                        txt_col = (255, 210, 100) if counted else (0, 255, 0)
                        cv2.putText(vis, lbl, (x, max(60 if args.speeds else 42, y - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, txt_col, 1, cv2.LINE_AA)

                status = f"Visible objects: {len(boxes)} | R: reset samples | Q: quit"
                if counter is not None:
                    status = f"Passed: {counter.total} | Visible: {len(show_boxes)} | C: reset count | R: resample | Q: quit"
            else:
                mask = np.zeros_like(lane)
                status = "Click a clean purple patch inside the belt | Q: quit"

            if args.video:
                status += " | Space: play/pause"

            if args.speeds:
                if marker_lane is not None:
                    cv2.line(vis, *marker_pts_ui, (255, 180, 30), 1)
                    for pt in pinhole_pts:
                        cv2.circle(vis, tuple(np.rint(pt).astype(int)), 5, (255, 180, 30), 1)

                if picking_markers:
                    belt_status = "Click two endpoints along the right-edge pinhole lane"
                elif marker_lane is None:
                    belt_status = "Belt speed: unavailable | M: select pinhole lane"
                else:
                    belt_status = f"Belt speed: {format_speed(belt_speed)} | Markers: {len(pinhole_pts)} | M: reselect lane"

            cv2.rectangle(vis, (0, 0), (vis.shape[1], 47 if args.speeds else 27), (0, 0, 0), -1)
            cv2.putText(vis, status, (7, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            if args.speeds:
                cv2.putText(vis, belt_status, (7, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 210, 100), 1, cv2.LINE_AA)

            cv2.imshow(PREVIEW_WIN, vis)
            cv2.imshow(MASK_WIN, mask)

            key = cv2.waitKey(25 if args.video else 1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(PREVIEW_WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                samples.clear()
                if args.speeds:
                    belt = BeltSpeed()
                    belt_speed = None
                    pinhole_pts = []
            if key == ord("m") and args.speeds:
                marker_pts_ui.clear()
                marker_lane = None
                picking_markers = True
                belt = BeltSpeed()
                belt_speed = None
                pinhole_pts = []
            if counter is not None and key in (ord("c"), ord("r")):
                counter.reset()
                last_tracked_idx = -1
            if args.video and key == ord(" "):
                paused = not paused

            if not paused:
                ret, frame = cap.read()
                now = perf_counter()
                if not ret:
                    break
                frame_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()