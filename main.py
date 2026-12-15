import argparse
import os
import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np


DEFAULT_PARAMS = {
    "max_width": 1000,
    "crop_margin_x": 0.08,
    "crop_margin_y": 0.15,
    "out_width": 400,
    "out_height": 130,
    "binary_method": "otsu",       # "otsu" | "adaptive"
    "min_quad_area_ratio": 0.25,
    "min_aspect": 1.2,
    "max_aspect": 6.5,
    "min_plate_score": 0.48,
    "iou_dedup_threshold": 0.45,
    "char_min_h_ratio": 0.35,
    "char_max_h_ratio": 0.95,
    "char_min_w_ratio": 0.01,
    "char_max_w_ratio": 0.20,
}


# ==========================================================================
# 1. INPUT & PREPROCESSING HELPERS (p1 + p2)
# ==========================================================================
def choose_image():
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select Car Image",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.jfif *.webp")],
    )
    root.destroy()
    return path


def resize_if_large(image, max_width=1000):
    h, w = image.shape[:2]
    if max_width and w > max_width:
        scale = max_width / float(w)
        return cv2.resize(image, (int(w * scale), int(h * scale)))
    return image


def man_grayscale(image):
    """Manual luminance grayscale conversion (BT.601 weights)."""
    if image.ndim == 2:
        return image.copy()
    b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    return np.clip(gray, 0, 255).astype(np.uint8)


def man_sobel_x(image, threshold=80):
    """Manual horizontal Sobel edge detector."""
    gx_mask = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    padded = np.pad(image, 1, mode="edge")
    gx = np.zeros_like(image, dtype=np.float32)
    for i in range(3):
        for j in range(3):
            region = padded[i : i + image.shape[0], j : j + image.shape[1]]
            gx += region * gx_mask[i, j]
    return np.where(np.abs(gx) > threshold, 255, 0).astype(np.uint8)


def otsu_threshold(gray):
    """Manual Otsu threshold maximizing between-class variance."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    if total == 0:
        return 128
    sum_all = np.dot(np.arange(256), hist)
    w_b, sum_b, best, thr = 0.0, 0.0, -1.0, 0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best:
            best, thr = var, t
    return thr


# ==========================================================================
# 2. CANDIDATE GENERATION, SCORING & NMS (p1 + p2)
# ==========================================================================
def find_candidates(gray):
    """Generate bounding-box plate candidates using multi-mask morphology."""
    height, width = gray.shape
    image_area = float(width * height)
    candidates = []

    enhanced = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.bilateralFilter(enhanced, 9, 75, 75)

    blackhat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    blackhat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, blackhat_kernel)

    gradient = np.abs(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3))
    if gradient.max() > 0:
        gradient = (gradient / gradient.max() * 255).astype(np.uint8)
    else:
        gradient = gradient.astype(np.uint8)

    _, threshold1 = cv2.threshold(
        gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    threshold2 = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
    )
    edges = cv2.Canny(blurred, 50, 150)

    for mask in (threshold1, threshold2, edges):
        for kernel_size in ((5, 3), (9, 3), (15, 5)):
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
            processed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            contours, _ = cv2.findContours(
                processed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if h == 0 or w < 30 or h < 12:
                    continue

                area = w * h
                ratio = w / float(h)
                area_ratio = area / image_area

                if not (0.85 <= ratio <= 6.5):
                    continue
                if not (0.0004 <= area_ratio <= 0.14):
                    continue

                contour_area = cv2.contourArea(contour)
                rectangularity = contour_area / float(area) if area else 0.0
                if rectangularity < 0.20:
                    continue

                candidates.append((x, y, w, h))

    return candidates, enhanced


def calculate_plate_score(gray, box):
    """Score a candidate box using edge density, character rhythm, contrast, and shape."""
    x, y, w, h = box
    roi = gray[y : y + h, x : x + w]
    if roi.size == 0 or h == 0:
        return 0.0

    roi_norm = cv2.resize(roi, (200, 80))

    contrast = min(np.std(roi_norm) / 80.0, 1.0)
    edges = cv2.Canny(roi_norm, 60, 160)

    vertical_projection = np.sum(edges > 0, axis=0)
    active_cols = vertical_projection > 10
    vertical_score = min(np.sum(active_cols) / 80.0, 1.0)

    groups = 0
    inside_group = False
    for val in active_cols.astype(np.uint8):
        if val and not inside_group:
            groups += 1
            inside_group = True
        elif not val:
            inside_group = False
    character_score = min(groups / 12.0, 1.0)

    horizontal_projection = np.sum(edges > 0, axis=1)
    horizontal_score = min(np.count_nonzero(horizontal_projection > 20) / 20.0, 1.0)

    dark_pixels = np.mean(roi_norm < 100)
    bright_pixels = np.mean(roi_norm > 150)
    color_score = min((dark_pixels + bright_pixels) * 1.5, 1.0)

    ratio = w / float(h)
    if ratio < 1.5:
        shape_score = 0.85
    elif ratio <= 5.5:
        shape_score = 1.0
    else:
        shape_score = 0.65

    return float(
        vertical_score * 0.25
        + character_score * 0.30
        + horizontal_score * 0.10
        + contrast * 0.15
        + color_score * 0.10
        + shape_score * 0.10
    )


def iou(a, b):
    """Intersection-over-Union of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def remove_duplicates(results, iou_threshold=0.45):
    """Non-maximum suppression on (score, box) tuples."""
    ranked = sorted(results, key=lambda item: item[0], reverse=True)
    selected = []
    for score, box in ranked:
        if any(iou(box, old_box) > iou_threshold for _, old_box in selected):
            continue
        selected.append((score, box))
    return selected


def detect_plate_box(image, params=DEFAULT_PARAMS):
    """Return (best_box, best_score) or (None, 0.0)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    candidates, enhanced = find_candidates(gray)
    if not candidates:
        return None, 0.0

    scored = [(calculate_plate_score(enhanced, box), box) for box in candidates]
    deduped = remove_duplicates(scored, iou_threshold=params["iou_dedup_threshold"])
    best_score, best_box = deduped[0]
    if best_score < params["min_plate_score"]:
        return None, best_score
    return best_box, best_score


# ==========================================================================
# 3. CROPPING, CORNER ESTIMATION & HOMOGRAPHY RECTIFICATION (p3)
# ==========================================================================
def crop_plate(image, box, margin_x=None, margin_y=None, params=DEFAULT_PARAMS):
    mx = params["crop_margin_x"] if margin_x is None else margin_x
    my = params["crop_margin_y"] if margin_y is None else margin_y
    H, W = image.shape[:2]
    x, y, w, h = box
    x1 = max(0, int(x - w * mx))
    y1 = max(0, int(y - h * my))
    x2 = min(W, int(x + w + w * mx))
    y2 = min(H, int(y + h + h * my))
    return image[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def order_points(pts):
    """Order 4 points as TL, TR, BR, BL."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float64,
    )


def _binarize_for_corners(gray, method):
    if method == "adaptive":
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -5
        )
    t = otsu_threshold(gray)
    return (gray > t).astype(np.uint8) * 255


def _quad_from_contour(cnt):
    pts = cnt.reshape(-1, 2).astype(np.float64)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]]
    )


def _polygon_area(q):
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def estimate_corners(crop, method=None, min_area_ratio=None, params=DEFAULT_PARAMS):
    """Estimate 4 corners (TL, TR, BR, BL) inside `crop`."""
    method = method or params["binary_method"]
    min_area_ratio = (
        params["min_quad_area_ratio"] if min_area_ratio is None else min_area_ratio
    )
    h, w = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    fallback = np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64
    )

    best, best_area = None, 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    for flip in (False, True):
        b = _binarize_for_corners(gray, method)
        if flip:
            b = 255 - b
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, kernel, iterations=2)
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, kernel)
        cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            hull = cv2.convexHull(c)
            if len(hull) < 4:
                continue
            q = _quad_from_contour(hull)
            area = _polygon_area(q)
            if area < min_area_ratio * w * h:
                continue
            hull_area = max(cv2.contourArea(hull), 1.0)
            if hull_area / max(area, 1.0) > 1.35:
                continue
            if area > best_area:
                best, best_area = q, area

    if best is None:
        return fallback, "fallback"
    return order_points(best), "contour"


def compute_homography(src, dst):
    """Solve 3x3 homography H mapping `src` -> `dst` via DLT."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i in range(4):
        x, y = src[i]
        u, v = dst[i]
        A[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        A[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[2 * i], b[2 * i + 1] = u, v
    h = np.linalg.solve(A, b)
    return np.append(h, 1.0).reshape(3, 3)


def warp_perspective(image, H, out_size):
    """Inverse-mapping perspective warp with bilinear interpolation."""
    ow, oh = out_size
    Hinv = np.linalg.inv(H)
    xs, ys = np.meshgrid(np.arange(ow), np.arange(oh))
    ones = np.ones_like(xs)
    dst = np.stack([xs, ys, ones], axis=-1).reshape(-1, 3).astype(np.float64)
    src = dst @ Hinv.T
    sx = src[:, 0] / src[:, 2]
    sy = src[:, 1] / src[:, 2]

    ih, iw = image.shape[:2]
    x0 = np.floor(sx).astype(int)
    y0 = np.floor(sy).astype(int)
    dx = (sx - x0)[:, None]
    dy = (sy - y0)[:, None]
    valid = (x0 >= 0) & (y0 >= 0) & (x0 < iw - 1) & (y0 < ih - 1)
    x0c = np.clip(x0, 0, iw - 2)
    y0c = np.clip(y0, 0, ih - 2)

    img = image.astype(np.float64)
    if img.ndim == 2:
        img = img[..., None]
    Ia = img[y0c, x0c]
    Ib = img[y0c, x0c + 1]
    Ic = img[y0c + 1, x0c]
    Id = img[y0c + 1, x0c + 1]
    out = (
        Ia * (1 - dx) * (1 - dy)
        + Ib * dx * (1 - dy)
        + Ic * (1 - dx) * dy
        + Id * dx * dy
    )
    out[~valid] = 0
    out = out.reshape(oh, ow, -1)
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return out[..., 0] if image.ndim == 2 else out


def rectify_plate(image, corners, out_w=None, out_h=None, params=DEFAULT_PARAMS):
    out_w = out_w or params["out_width"]
    out_h = out_h or params["out_height"]
    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float64,
    )
    H = compute_homography(order_points(corners), dst)
    return warp_perspective(image, H, (out_w, out_h)), H


def character_mask(plate_rect, params=DEFAULT_PARAMS):
    """Extract character-like connected components from a rectified plate."""
    gray = (
        cv2.cvtColor(plate_rect, cv2.COLOR_BGR2GRAY)
        if plate_rect.ndim == 3
        else plate_rect
    )
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    H, W = gray.shape

    t = otsu_threshold(gray)
    dark = (gray <= t).astype(np.uint8) * 255
    light = 255 - dark
    binary = dark if dark.mean() < light.mean() else light

    bx, by = int(W * 0.02), int(H * 0.06)
    binary[:by, :] = 0
    binary[-by:, :] = 0
    binary[:, :bx] = 0
    binary[:, -bx:] = 0

    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    mask = np.zeros_like(binary)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (params["char_min_h_ratio"] * H <= h <= params["char_max_h_ratio"] * H):
            continue
        if not (params["char_min_w_ratio"] * W <= w <= params["char_max_w_ratio"] * W):
            continue
        if area < 0.2 * w * h:
            continue
        mask[labels == i] = 255
        boxes.append((int(x), int(y), int(w), int(h)))
    boxes.sort(key=lambda b: b[0])
    return mask, boxes


# ==========================================================================
# 4. METRICS & FULL PIPELINE
# ==========================================================================
def crop_success_rate(results):
    if not results:
        return 0.0
    return 100.0 * sum(1 for r in results if r) / len(results)


def corner_error(est, gt):
    return float(
        np.mean(np.linalg.norm(order_points(est) - order_points(gt), axis=1))
    )


def run_pipeline(image, box=None, **overrides):
    """Run full detection + crop + corner + rectification + character mask pipeline."""
    P = dict(DEFAULT_PARAMS)
    P.update(overrides)

    work_img = resize_if_large(image, max_width=P["max_width"])
    score = None
    if box is None:
        box, score = detect_plate_box(work_img, params=P)
        if box is None:
            return None

    crop, (x1, y1, x2, y2) = crop_plate(work_img, box, params=P)
    corners_local, how = estimate_corners(crop, params=P)
    corners = corners_local + np.array([x1, y1], dtype=np.float64)
    rect, H = rectify_plate(work_img, corners, params=P)
    mask, cboxes = character_mask(rect, params=P)

    aspect = float(
        np.linalg.norm(corners[1] - corners[0])
        / max(np.linalg.norm(corners[3] - corners[0]), 1e-6)
    )
    valid = (P["min_aspect"] <= aspect <= P["max_aspect"]) and (how == "contour")

    ann = work_img.copy()
    bx, by, bw, bh = box
    cv2.rectangle(ann, (bx, by), (bx + bw, by + bh), (255, 200, 0), 1)
    cv2.polylines(
        ann, [corners.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2
    )
    for idx, pt in enumerate(corners):
        px, py = int(pt[0]), int(pt[1])
        cv2.circle(ann, (px, py), 4, (0, 0, 255), -1)
        cv2.putText(
            ann,
            str(idx),
            (px + 4, py - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 0),
            1,
        )

    label = f"PLATE ({score:.2f})" if score is not None else "PLATE"
    cv2.putText(
        ann,
        label,
        (bx, max(by - 8, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
    )

    return {
        "image": work_img,
        "box": box,
        "score": score,
        "crop": crop,
        "corners": corners,
        "how": how,
        "rectified": rect,
        "mask": mask,
        "char_boxes": cboxes,
        "annotated": ann,
        "valid": valid,
        "aspect": aspect,
        "H": H,
    }


def save_outputs(result, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    paths = {
        "crop": os.path.join(out_dir, "1_crop.png"),
        "rectified": os.path.join(out_dir, "2_rectified.png"),
        "mask": os.path.join(out_dir, "3_char_mask.png"),
        "annotated": os.path.join(out_dir, "4_annotated.png"),
    }
    cv2.imwrite(paths["crop"], result["crop"])
    cv2.imwrite(paths["rectified"], result["rectified"])
    cv2.imwrite(paths["mask"], result["mask"])
    cv2.imwrite(paths["annotated"], result["annotated"])
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Merged License Plate Detection & Rectification Pipeline"
    )
    parser.add_argument("image", nargs="?", help="Path to input image (or omit for dialog)")
    parser.add_argument("--box", nargs=4, type=int, help="Manual box: x y w h")
    parser.add_argument("--out", default="plate_output", help="Output directory")
    parser.add_argument("--max-width", type=int, default=DEFAULT_PARAMS["max_width"])
    parser.add_argument("--out-width", type=int, default=DEFAULT_PARAMS["out_width"])
    parser.add_argument("--out-height", type=int, default=DEFAULT_PARAMS["out_height"])
    parser.add_argument(
        "--binary", choices=["otsu", "adaptive"], default=DEFAULT_PARAMS["binary_method"]
    )
    parser.add_argument("--show", action="store_true", help="Display visual windows")
    args = parser.parse_args()

    image_path = args.image if args.image else choose_image()
    if not image_path:
        print("No image selected.")
        return

    image = cv2.imread(image_path)
    if image is None:
        raise SystemExit(f"Cannot read image: {image_path}")

    box = tuple(args.box) if args.box else None
    result = run_pipeline(
        image,
        box=box,
        max_width=args.max_width,
        out_width=args.out_width,
        out_height=args.out_height,
        binary_method=args.binary,
    )
    if result is None:
        print("No reliable license plate detected. Try passing --box x y w h.")
        return

    saved = save_outputs(result, args.out)
    print(
        f"Box: {result['box']} | Score: {result['score']} | "
        f"Corners: {result['corners'].round(1).tolist()} | "
        f"Method: {result['how']} | Valid: {result['valid']} | "
        f"Chars: {len(result['char_boxes'])}"
    )
    for k, p in saved.items():
        print(f"Saved {k}: {p}")

    if args.show:
        for name in ("crop", "rectified", "mask", "annotated"):
            cv2.imshow(name, result[name])
        cv2.waitKey(0)


if __name__ == "__main__":
    main()