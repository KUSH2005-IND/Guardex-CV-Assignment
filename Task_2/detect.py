import argparse
import math
import os
import sys
import time
import tracemalloc
from collections import Counter
from statistics import median

import cv2
import numpy as np

# Run single-threaded to simulate a single-core edge CPU
cv2.setNumThreads(1)

H_BINS, S_BINS = 24, 8
NORM_SIZE = 64
MIN_CHROMA_DIST = 12

BOX_COLORS = [
    (0, 0, 230),
    (0, 140, 255),
    (0, 200, 0),
    (230, 120, 0),
    (200, 0, 200),
    (0, 200, 200),
]
UNKNOWN_COLOR = (128, 128, 128)

K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def resize_to_width(img, width):
    h, w = img.shape[:2]
    if width <= 0 or w <= width:
        return img
    new_h = int(round(h * (width / w)))
    return cv2.resize(img, (width, new_h), interpolation=cv2.INTER_AREA)


def foreground_mask(bgr):
    """Segment objects using Lab (a*, b*) chroma distance from the border background."""
    blurred = cv2.GaussianBlur(bgr, (5, 5), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)

    h, w = lab.shape[:2]
    b = max(4, int(0.04 * min(h, w)))
    border = np.concatenate([
        lab[:b].reshape(-1, 3),
        lab[-b:].reshape(-1, 3),
        lab[:, :b].reshape(-1, 3),
        lab[:, -b:].reshape(-1, 3),
    ])

    bg = np.median(border, axis=0)
    chroma_dist = np.linalg.norm(lab[..., 1:] - bg[1:], axis=2)
    border_noise = np.percentile(np.linalg.norm(border[:, 1:] - bg[1:], axis=1), 99)
    thresh = max(MIN_CHROMA_DIST, 1.1 * border_noise)

    mask = (chroma_dist > thresh).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, K5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, K5)

    # Fill small stem/glare pinholes without closing gaps between touching items
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        if cv2.contourArea(cnt) < 500:
            cv2.drawContours(mask, [cnt], -1, 255, -1)

    return mask


def split_touching(bgr, mask, split_frac):
    """Separate touching items using distance-transform local peaks and L* crease valleys."""
    blurred = cv2.GaussianBlur(bgr, (5, 5), 0)
    L = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    crease = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, bh_kernel)

    peak_win = max(45, int(round(0.072 * min(mask.shape))) | 1)
    num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    seeds_vis = np.zeros_like(mask)
    markers = np.ones(mask.shape, np.int32)
    next_id = 2

    for i in range(1, num_cc):
        x, y, w, h, area = stats[i]
        inside = cc_labels[y:y + h, x:x + w] == i
        blob_mask = inside.astype(np.uint8) * 255

        cnts, _ = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perim = cv2.arcLength(cnts[0], True) if cnts else 0.0
        circ = (4 * math.pi * area / (perim * perim)) if perim > 0 else 1.0

        dist = cv2.distanceTransform(blob_mask, cv2.DIST_L2, 5)
        if circ < 0.72:
            dist = np.maximum(0.0, dist - 0.65 * crease[y:y + h, x:x + w])
        dist = cv2.GaussianBlur(dist, (5, 5), 0)

        peak = dist[inside].max()
        if peak <= 0:
            continue

        local_max = dist == cv2.dilate(dist, np.ones((peak_win, peak_win), np.uint8))
        min_radius = max(16.0, split_frac * peak)
        seed = (inside & local_max & (dist > min_radius)).astype(np.uint8)
        seed = cv2.dilate(seed, K3)
        seeds_vis[y:y + h, x:x + w][seed > 0] = 255

        k, seed_labels = cv2.connectedComponents(seed)
        sub_markers = markers[y:y + h, x:x + w]

        if k <= 2:
            sub_markers[inside] = next_id
            next_id += 1
            continue

        # Assign each pixel in the blob to its nearest seed center
        inv_seed = np.where(seed > 0, 0, 255).astype(np.uint8)
        _, nearest = cv2.distanceTransformWithLabels(
            inv_seed, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP
        )
        lut = np.zeros(int(nearest.max()) + 1, np.int32)
        for s in range(1, k):
            ys, xs = np.nonzero(seed_labels == s)
            lut[nearest[ys[0], xs[0]]] = next_id + s - 1

        sub_markers[inside] = lut[nearest[inside]]
        next_id += k - 1

    return markers, seeds_vis


def describe_region(bgr_crop, mask_crop):
    """Extract normalized H-S histogram, base Lab a* value, and Laplacian roughness."""
    img = cv2.resize(bgr_crop, (NORM_SIZE, NORM_SIZE), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask_crop, (NORM_SIZE, NORM_SIZE), interpolation=cv2.INTER_NEAREST)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab_a = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 1].astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)

    # Exclude specular highlights and deep shadows
    non_glare = ((hsv[..., 1] >= 35) | (hsv[..., 2] <= 220)) & (hsv[..., 2] >= 35)
    valid = cv2.bitwise_and(mask, non_glare.astype(np.uint8) * 255)
    if cv2.countNonZero(valid) < 20:
        valid = mask

    hist = cv2.calcHist([hsv], [0, 1], valid, [H_BINS, S_BINS], [0, 180, 0, 256])
    wrapped = np.vstack([hist[-1:], hist, hist[:1]])
    hist = cv2.GaussianBlur(wrapped, (3, 3), 0.65)[1:-1]
    cv2.normalize(hist, hist, 1, 0, cv2.NORM_L1)

    fg = valid > 0
    tex = float(lap[fg].std()) if np.any(fg) else 0.0
    a_base = float(np.percentile(lab_a[fg], 25)) if np.any(fg) else 128.0
    return {"hist": hist, "a": a_base, "tex": tex}


def load_exemplar(path):
    """Load an exemplar crop and mask out any surrounding background."""
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read exemplar: {path}")

    fg = foreground_mask(img)
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_crop_area = 0.05 * img.shape[0] * img.shape[1]

    if cnts and cv2.contourArea(max(cnts, key=cv2.contourArea)) > min_crop_area:
        mask = np.zeros_like(fg)
        cv2.drawContours(mask, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
        mask = cv2.erode(mask, K3, iterations=2)
    else:
        h, w = img.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        cv2.ellipse(mask, (w // 2, h // 2), (max(1, int(w * 0.4)), max(1, int(h * 0.4))), 0, 0, 360, 255, -1)

    return describe_region(img, mask)


def combined_dist(desc, ex):
    d_hist = cv2.compareHist(desc["hist"], ex["hist"], cv2.HISTCMP_BHATTACHARYYA)
    d_a = min(1.0, abs(desc["a"] - ex["a"]) / 30.0)
    d_tex = min(1.0, abs(desc["tex"] - ex["tex"]) / 25.0)
    return 0.60 * d_hist + 0.30 * d_a + 0.10 * d_tex, d_hist, d_tex


def detect(bgr, exemplars, args):
    timing = {}

    t0 = time.perf_counter()
    mask = foreground_mask(bgr)
    timing["mask"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    markers, seeds = split_touching(bgr, mask, args.split)
    timing["split"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    min_area = args.min_area * bgr.shape[0] * bgr.shape[1]
    detections = []

    for lbl in range(2, int(markers.max()) + 1):
        reg = (markers == lbl).astype(np.uint8) * 255
        if cv2.countNonZero(reg) < min_area:
            continue

        x0, y0, w_box, h_box = cv2.boundingRect(reg)
        reg_crop = reg[y0:y0 + h_box, x0:x0 + w_box]

        cnts, _ = cv2.findContours(reg_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue

        cnt = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        perim = cv2.arcLength(cnt, True)
        circ = (4 * math.pi * area / (perim * perim)) if perim > 0 else 0.0
        if circ < args.min_circ:
            continue

        core = cv2.erode(reg_crop, K3, iterations=2)
        if cv2.countNonZero(core) < 20:
            core = reg_crop

        desc = describe_region(bgr[y0:y0 + h_box, x0:x0 + w_box], core)
        scores = {
            name: min(combined_dist(desc, ex)[0] for ex in ex_list)
            for name, ex_list in exemplars.items()
        }

        best_cls = min(scores, key=scores.get)
        best_dist = scores[best_cls]
        label = best_cls if best_dist <= args.tau else "unknown"

        detections.append({
            "box": (x0, y0, w_box, h_box),
            "label": label,
            "best_dist": best_dist,
            "area": area,
            "circ": circ,
            "dists": scores,
        })

    timing["describe+match"] = time.perf_counter() - t0
    timing["total"] = sum(timing.values())
    return detections, mask, seeds, markers, timing


def annotate(img, detections, class_names, timing_ms):
    out = img.copy()
    colors = {name: BOX_COLORS[i % len(BOX_COLORS)] for i, name in enumerate(class_names)}
    scale = max(0.5, img.shape[1] / 1000)
    thickness = max(1, int(round(scale * 2)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        x, y, w, h = det["box"]
        col = colors.get(det["label"], UNKNOWN_COLOR)
        tag = f"{det['label']} {det['best_dist']:.2f}"

        cv2.rectangle(out, (x, y), (x + w, y + h), col, thickness)
        (tw, th), _ = cv2.getTextSize(tag, font, scale * 0.65, thickness)
        ty = max(th + 6, y - 4)
        cv2.rectangle(out, (x, ty - th - 4), (x + tw + 6, ty + 2), col, -1)
        cv2.putText(out, tag, (x + 3, ty - 2), font, scale * 0.65, (255, 255, 255), thickness, cv2.LINE_AA)

    counts = Counter(d["label"] for d in detections)
    banner = "  ".join(f"{name}: {counts.get(name, 0)}" for name in class_names)
    if counts.get("unknown"):
        banner += f"  unknown: {counts['unknown']}"
    banner += f"  | {timing_ms:.0f} ms"

    (tw, th), _ = cv2.getTextSize(banner, font, scale * 0.7, thickness)
    cv2.rectangle(out, (0, 0), (tw + 12, th + 14), (255, 255, 255), -1)
    cv2.putText(out, banner, (6, th + 6), font, scale * 0.7, (0, 0, 0), thickness, cv2.LINE_AA)
    return out


def colorize_markers(markers):
    rng = np.random.RandomState(0)
    palette = rng.randint(60, 255, (int(markers.max()) + 2, 3)).astype(np.uint8)
    vis = palette[np.where(markers < 0, 0, markers)]
    vis[markers <= 1] = 0
    vis[markers == -1] = 255
    return vis


def main():
    tracemalloc.start()

    parser = argparse.ArgumentParser(description="Classical CV edge object detector.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--exemplar", action="append", required=True, help="Exemplar image path (repeat per class)")
    parser.add_argument("--width", type=int, default=640, help="Resize width (0 = original)")
    parser.add_argument("--tau", type=float, default=0.60, help="Max match distance to accept a class")
    parser.add_argument("--split", type=float, default=0.45, help="Seed threshold fraction of distance peak")
    parser.add_argument("--min-area", type=float, default=0.002, help="Min object area fraction")
    parser.add_argument("--min-circ", type=float, default=0.4, help="Min circularity")
    parser.add_argument("--repeat", type=int, default=1, help="Number of timed runs")
    parser.add_argument("--out", default="output")
    parser.add_argument("--debug", default="debug")
    parser.add_argument("--verbose", action="store_true", help="Print per-object distances")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"Could not read image: {args.image}")
    img = resize_to_width(img, args.width)

    exemplars = {}
    for path in args.exemplar:
        stem = os.path.splitext(os.path.basename(path))[0]
        cls_name = stem.rstrip("0123456789_")
        exemplars.setdefault(cls_name, []).append(load_exemplar(path))
    class_names = list(exemplars)

    if len(class_names) > 1:
        print("Exemplar separation (0 = identical, 1 = disjoint):")
        for i in range(len(class_names)):
            for j in range(i + 1, len(class_names)):
                d, d_h, d_t = min(
                    (combined_dist(a, b) for a in exemplars[class_names[i]] for b in exemplars[class_names[j]]),
                    key=lambda x: x[0],
                )
                print(f"  {class_names[i]} vs {class_names[j]}: {d:.3f} (color={d_h:.3f}, tex={d_t:.3f})")

    detections, mask, seeds, markers, timing = detect(img, exemplars, args)

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.debug, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.image))[0]
    out_path = os.path.join(args.out, f"{stem}_detected.png")

    cv2.imwrite(out_path, annotate(img, detections, class_names, timing["total"] * 1000))
    cv2.imwrite(os.path.join(args.debug, f"{stem}_1_mask.png"), mask)
    cv2.imwrite(os.path.join(args.debug, f"{stem}_2_seeds.png"), seeds)
    cv2.imwrite(os.path.join(args.debug, f"{stem}_3_watershed.png"), colorize_markers(markers))

    counts = Counter(d["label"] for d in detections)
    print(f"\nImage {img.shape[1]}x{img.shape[0]} | Objects: {len(detections)}")
    for name in class_names:
        print(f"  {name}: {counts.get(name, 0)}")
    if counts.get("unknown"):
        print(f"  unknown: {counts['unknown']}")

    if args.verbose:
        for i, d in enumerate(sorted(detections, key=lambda x: (x["box"][1], x["box"][0]))):
            scores_str = "  ".join(f"{k}={v:.2f}" for k, v in d["dists"].items())
            print(f"  #{i:02d} box={d['box']} area={d['area']:.0f} circ={d['circ']:.2f} -> {d['label']} [{scores_str}]")

    runs = [timing]
    if args.repeat > 1:
        for _ in range(args.repeat):
            runs.append(detect(img, exemplars, args)[4])
        runs = runs[1:]  # drop warm-up run

    print(f"\nTiming (median of {len(runs)} run(s), single thread, ms):")
    for k in runs[0]:
        print(f"  {k:<16}{median(r[k] for r in runs) * 1000:8.2f}")

    _, peak_bytes = tracemalloc.get_traced_memory()
    print(f"Peak Python allocation: {peak_bytes / (1024 * 1024):.1f} MB")
    print(f"Saved: {out_path} and {args.debug}/")


if __name__ == "__main__":
    main()