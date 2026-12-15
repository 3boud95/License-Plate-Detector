import cv2
import numpy as np

PARAMS = {
    "crop_margin_x": 0.08,       # extra margin around the box (fraction of w)
    "crop_margin_y": 0.15,       # extra margin around the box (fraction of h)
    "out_width": 400,            # rectified plate width  (px)
    "out_height": 130,           # rectified plate height (px)
    "binary_method": "otsu",     # "otsu" | "adaptive"
    "min_quad_area_ratio": 0.25, # corner quad must cover >= this part of the crop
    "min_aspect": 1.2,           # valid plate aspect ratio range (after rectify)
    "max_aspect": 6.5,
    "char_min_h_ratio": 0.35,    # character blob min height / plate height
    "char_max_h_ratio": 0.95,
    "char_min_w_ratio": 0.01,
    "char_max_w_ratio": 0.20,
    "iou_threshold": 0.5,        # crop counted as success if IoU >= this
}


# ==========================================================================
# 1. CROP
# ==========================================================================
def crop_plate(image, box, margin_x=None, margin_y=None):
    """Crop the plate from the original image. box = (x, y, w, h).
    Returns (crop, (x1, y1, x2, y2)) - offsets are needed to map corners back."""
    mx = PARAMS["crop_margin_x"] if margin_x is None else margin_x
    my = PARAMS["crop_margin_y"] if margin_y is None else margin_y
    H, W = image.shape[:2]
    x, y, w, h = box
    x1 = max(0, int(x - w * mx))
    y1 = max(0, int(y - h * my))
    x2 = min(W, int(x + w + w * mx))
    y2 = min(H, int(y + h + h * my))
    return image[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


# ==========================================================================
# 2. CORNER ESTIMATION
# ==========================================================================
def order_points(pts):
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left.
    TL = smallest x+y, BR = largest x+y, TR = smallest y-x, BL = largest y-x."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float64)


def otsu_threshold(gray):
    """Manual Otsu: maximise between-class variance over the histogram."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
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
        m_b, m_f = sum_b / w_b, (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best:
            best, thr = var, t
    return thr


def _binarize(gray, method):
    if method == "adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 31, -5)
    t = otsu_threshold(gray)
    # plate background is usually the brighter/more uniform region
    binary = (gray > t).astype(np.uint8) * 255
    if binary.mean() > 200:        # inverted case (mostly white) - keep as is
        return binary
    return binary


def _quad_from_contour(cnt):
    """Corners of a contour by the extreme-point method (manual):
    the points with min/max (x+y) and (y-x) are the 4 corners.
    Works for rotated/perspective quads, unlike an axis aligned bbox."""
    pts = cnt.reshape(-1, 2).astype(np.float64)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]])


def _polygon_area(q):
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def estimate_corners(crop, method=None, min_area_ratio=None):
    """Estimate the 4 plate corners INSIDE the crop.
    Returns (corners_4x2 ordered TL,TR,BR,BL, how) where how is 'contour'
    or 'fallback' (crop rectangle when no good quad was found)."""
    method = method or PARAMS["binary_method"]
    min_area_ratio = min_area_ratio or PARAMS["min_quad_area_ratio"]
    h, w = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    fallback = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)

    best, best_area = None, 0.0
    for flip in (False, True):        # light plate on dark / dark plate on light
        b = _binarize(gray, method)
        if flip:
            b = 255 - b
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, k, iterations=2)
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, k)
        cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            hull = cv2.convexHull(c)
            if len(hull) < 4:
                continue
            q = _quad_from_contour(hull)
            area = _polygon_area(q)
            # reject blobs touching nearly the whole crop (= background) unless nothing else
            if area < min_area_ratio * w * h:
                continue
            hull_area = max(cv2.contourArea(hull), 1.0)
            if hull_area / max(area, 1.0) > 1.35:      # quad does not fit the blob
                continue
            if area > best_area:
                best, best_area = q, area
    if best is None:
        return fallback, "fallback"
    return order_points(best), "contour"


# ==========================================================================
# 3. PERSPECTIVE TRANSFORM (manual)
# ==========================================================================
def compute_homography(src, dst):
    """Solve the 3x3 homography H (dst ~ H @ src) from 4 point pairs.
    Each pair gives 2 equations -> 8x8 linear system A h = b, with h33 = 1."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    A = np.zeros((8, 8))
    b = np.zeros(8)
    for i in range(4):
        x, y = src[i]
        u, v = dst[i]
        A[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        A[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[2 * i], b[2 * i + 1] = u, v
    h = np.linalg.solve(A, b)
    return np.append(h, 1.0).reshape(3, 3)


def apply_homography(H, pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    ones = np.ones((len(pts), 1))
    p = np.hstack([pts, ones]) @ H.T
    return p[:, :2] / p[:, 2:3]


def warp_perspective(image, H, out_size):
    """Manual warp by INVERSE mapping + bilinear interpolation.
    out_size = (width, height). H maps source -> destination."""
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
    out = (Ia * (1 - dx) * (1 - dy) + Ib * dx * (1 - dy)
           + Ic * (1 - dx) * dy + Id * dx * dy)
    out[~valid] = 0
    out = out.reshape(oh, ow, -1)
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return out[..., 0] if image.ndim == 2 else out


def rectify_plate(image, corners, out_w=None, out_h=None):
    """Warp the quad `corners` (TL,TR,BR,BL in ORIGINAL image coords) to a
    front-view rectangle. Returns (rectified, H)."""
    out_w = out_w or PARAMS["out_width"]
    out_h = out_h or PARAMS["out_height"]
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
                   np.float64)
    H = compute_homography(order_points(corners), dst)
    return warp_perspective(image, H, (out_w, out_h)), H


# ==========================================================================
# 4. OPTIONAL CHARACTER MASK (regions only - no recognition)
# ==========================================================================
def character_mask(plate_rect, method=None):
    """Return (mask, boxes). mask is white where character-like blobs are.
    No OCR - only geometry filters on connected components."""
    method = method or PARAMS["binary_method"]
    gray = cv2.cvtColor(plate_rect, cv2.COLOR_BGR2GRAY) if plate_rect.ndim == 3 else plate_rect
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    H, W = gray.shape

    t = otsu_threshold(gray)
    dark = (gray <= t).astype(np.uint8) * 255      # candidate: dark chars on light plate
    light = 255 - dark                              # candidate: light chars on dark plate
    # chars are the minority colour on the plate
    binary = dark if dark.mean() < light.mean() else light

    # ignore the outer border strip (plate frame)
    bx, by = int(W * 0.02), int(H * 0.06)
    binary[:by, :] = 0; binary[-by:, :] = 0
    binary[:, :bx] = 0; binary[:, -bx:] = 0

    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    mask = np.zeros_like(binary)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (PARAMS["char_min_h_ratio"] * H <= h <= PARAMS["char_max_h_ratio"] * H):
            continue
        if not (PARAMS["char_min_w_ratio"] * W <= w <= PARAMS["char_max_w_ratio"] * W):
            continue
        if area < 0.2 * w * h:      # too thin / noisy
            continue
        mask[labels == i] = 255
        boxes.append((int(x), int(y), int(w), int(h)))
    boxes.sort(key=lambda b: b[0])
    return mask, boxes


# ==========================================================================
# 5. METRICS (manual)
# ==========================================================================
def iou(a, b):
    """IoU of two boxes (x, y, w, h)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def crop_success_rate(results):
    """results: list of bool (crop succeeded). Returns percentage."""
    if not results:
        return 0.0
    return 100.0 * sum(1 for r in results if r) / len(results)


def corner_error(est, gt):
    """Mean euclidean distance (px) between ordered estimated and GT corners."""
    return float(np.mean(np.linalg.norm(order_points(est) - order_points(gt), axis=1)))


# ==========================================================================
# 6. FULL PIPELINE
# ==========================================================================
def process_image(image, box, **overrides):
    """Run Person 3 pipeline on one image + selected plate box.
    Returns dict with: crop, corners (original coords), how, rectified, mask,
    char_boxes, annotated, valid."""
    P = dict(PARAMS)
    P.update(overrides)
    PARAMS.update(P)

    crop, (x1, y1, x2, y2) = crop_plate(image, box)
    corners_local, how = estimate_corners(crop)
    corners = corners_local + np.array([x1, y1])        # back to original coords
    rect, H = rectify_plate(image, corners)
    mask, cboxes = character_mask(rect)

    aspect = float(np.linalg.norm(corners[1] - corners[0]) /
                   max(np.linalg.norm(corners[3] - corners[0]), 1e-6))
    valid = (PARAMS["min_aspect"] <= aspect <= PARAMS["max_aspect"]) and how == "contour"

    ann = image.copy()
    cv2.polylines(ann, [corners.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
    for i, p in enumerate(corners):
        cv2.circle(ann, tuple(int(v) for v in p), 4, (0, 0, 255), -1)
        cv2.putText(ann, str(i), (int(p[0]) + 4, int(p[1]) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
    return dict(crop=crop, corners=corners, how=how, rectified=rect, mask=mask,
                char_boxes=cboxes, annotated=ann, valid=valid, aspect=aspect, H=H)


def detect_box(image):
    """Use Person 2's detector (p2_detector.py) to get the best plate box."""
    import p2_detector as p2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cands, enhanced = p2.find_candidates(gray)
    res = [(p2.calculate_plate_score(enhanced, b), b) for b in cands]
    if not res:
        return None
    res = p2.remove_duplicates(res)
    score, box = res[0]
    return box if score >= 0.48 else None


if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser(description="Person 3 - plate crop + rectification")
    ap.add_argument("image")
    ap.add_argument("--box", nargs=4, type=int, help="x y w h (else auto-detect)")
    ap.add_argument("--out", default="p3_output")
    ap.add_argument("--margin-x", type=float, default=PARAMS["crop_margin_x"])
    ap.add_argument("--margin-y", type=float, default=PARAMS["crop_margin_y"])
    ap.add_argument("--out-width", type=int, default=PARAMS["out_width"])
    ap.add_argument("--out-height", type=int, default=PARAMS["out_height"])
    ap.add_argument("--binary", choices=["otsu", "adaptive"], default="otsu")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit("cannot read image")
    box = tuple(a.box) if a.box else detect_box(img)
    if box is None:
        raise SystemExit("no plate box (detector failed) - pass --box x y w h")
    r = process_image(img, box, crop_margin_x=a.margin_x, crop_margin_y=a.margin_y,
                      out_width=a.out_width, out_height=a.out_height,
                      binary_method=a.binary)
    os.makedirs(a.out, exist_ok=True)
    cv2.imwrite(f"{a.out}/1_original_crop.png", r["crop"])
    cv2.imwrite(f"{a.out}/2_rectified.png", r["rectified"])
    cv2.imwrite(f"{a.out}/3_char_mask.png", r["mask"])
    cv2.imwrite(f"{a.out}/4_annotated.png", r["annotated"])
    print("corners:", r["corners"].round(1).tolist(), "| method:", r["how"],
          "| valid:", r["valid"], "| chars:", len(r["char_boxes"]))
    if a.show:
        for n in ("crop", "rectified", "mask", "annotated"):
            cv2.imshow(n, r[n]);
        cv2.waitKey(0)