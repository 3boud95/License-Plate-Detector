
import os
import json
import cv2
import numpy as np




def man_sobel_x(image, threshold=80):
    """Manual Sobel (horizontal gradient) + threshold."""
    gx_mask = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ])

    padded = np.pad(image, 1, mode="edge")
    gx = np.zeros_like(image, dtype=np.float32)

    for i in range(3):
        for j in range(3):
            region = padded[i:i + image.shape[0], j:j + image.shape[1]]
            gx += region * gx_mask[i, j]

    edges = np.where(np.abs(gx) > threshold, 255, 0)
    return edges.astype(np.uint8)


def man_graycale(image):
    """Manual BGR -> grayscale (OpenCV channel order is B, G, R)."""
    b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    return gray.astype(np.uint8)


def resize_like_part1(img):
    """Resize rule used by Part 1. All boxes live in this resized image."""
    h, w = img.shape[:2]
    if w > 1000:
        scale = w / 1000
        img = cv2.resize(img, (int(w / scale), int(h / scale)))
    return img


def preprocessing(img, verbose=True):
    img = resize_like_part1(img)

    img_gray = man_graycale(img)
    img_blured = cv2.GaussianBlur(img_gray, (3, 3), 0)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img_blured)

    edges = man_sobel_x(enhanced)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    output = img.copy()
    height, width = closed.shape[:2]
    img_area = height * width

    if verbose:
        print("\nTotal contours:", len(contours))

    min_width, min_height = 30, 8
    min_area_ratio, max_area_ratio = 0.001, 0.15
    min_aspect_ratio, max_aspect_ratio = 1.5, 6.0

    rejected = {"dimensions": 0, "area_ratio": 0, "aspect_ratio": 0}
    candidates = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if h == 0:
            continue

        area = w * h
        aspect_ratio = w / float(h)
        contour_area = cv2.contourArea(contour)
        rectangularity = contour_area / float(area)
        area_ratio = area / float(img_area)

        # every contour in red
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 0, 255), 1)

        if w < min_width or h < min_height:
            rejected["dimensions"] += 1
            continue
        if not (min_area_ratio <= area_ratio <= max_area_ratio):
            rejected["area_ratio"] += 1
            continue
        if not (min_aspect_ratio <= aspect_ratio <= max_aspect_ratio):
            rejected["aspect_ratio"] += 1
            continue

        candidates.append({
            "box": (x, y, w, h),
            "area": area,
            "aspect_ratio": aspect_ratio,
            "rectangularity": rectangularity
        })

        # accepted in green
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)

    if verbose:
        print("Rejected candidates:", rejected)
        print("Accepted candidates:", len(candidates))

    return candidates, output, img_gray, enhanced, edges, closed


PARAMS = {
    # hard filters
    "min_width": 40,
    "min_height": 12,
    "max_width_ratio": 0.8,        # box width  / image width
    "max_height_ratio": 0.4,       # box height / image height
    "min_area_ratio": 0.002,
    "max_area_ratio": 0.12,
    "min_aspect": 1.8,
    "max_aspect": 6.0,
    "min_rectangularity": 0.30,
    "min_edge_density": 0.05,
    "max_edge_density": 0.70,

    # scoring
    "target_aspect": 4.0,
    "aspect_tolerance": 2.5,
    "ideal_edge_density": 0.25,
    "preferred_area_ratio": (0.005, 0.08),
    "weights": {"aspect": 0.30, "rectangularity": 0.25,
                "edge_density": 0.30, "size": 0.15},

    # evaluation
    "iou_threshold": 0.5,
}

GT_FILE = "ground_truth.json"
OUT_DIR = "outputs"



def edge_density(edges, box):
    """Fraction of edge pixels (255) inside the box."""
    x, y, w, h = box
    region = edges[y:y + h, x:x + w]
    if region.size == 0:
        return 0.0
    return float(np.count_nonzero(region)) / region.size


def filter_candidates(candidates, edges, img_shape, p=PARAMS):
    H, W = img_shape[:2]
    img_area = H * W
    kept = []
    rejected = {"width_height": 0, "area": 0, "aspect": 0,
                "rectangularity": 0, "edge_density": 0}

    for c in candidates:
        x, y, w, h = c["box"]
        area_ratio = (w * h) / float(img_area)
        density = edge_density(edges, c["box"])

        if (w < p["min_width"] or h < p["min_height"] or
                w > p["max_width_ratio"] * W or h > p["max_height_ratio"] * H):
            rejected["width_height"] += 1
        elif not (p["min_area_ratio"] <= area_ratio <= p["max_area_ratio"]):
            rejected["area"] += 1
        elif not (p["min_aspect"] <= c["aspect_ratio"] <= p["max_aspect"]):
            rejected["aspect"] += 1
        elif c["rectangularity"] < p["min_rectangularity"]:
            rejected["rectangularity"] += 1
        elif not (p["min_edge_density"] <= density <= p["max_edge_density"]):
            rejected["edge_density"] += 1
        else:
            item = dict(c)
            item["area_ratio"] = area_ratio
            item["edge_density"] = density
            kept.append(item)

    return kept, rejected


def _clip01(v):
    return max(0.0, min(1.0, v))


def score_candidate(c, p=PARAMS):
    lo, hi = p["preferred_area_ratio"]
    ar = c["area_ratio"]
    if lo <= ar <= hi:
        size = 1.0
    elif ar < lo:
        size = _clip01(ar / lo)
    else:
        size = _clip01(hi / ar)

    parts = {
        "aspect": _clip01(1 - abs(c["aspect_ratio"] - p["target_aspect"])
                          / p["aspect_tolerance"]),
        "rectangularity": _clip01(c["rectangularity"]),
        "edge_density": _clip01(1 - abs(c["edge_density"] - p["ideal_edge_density"])
                                / p["ideal_edge_density"]),
        "size": size,
    }
    total = sum(p["weights"][k] * parts[k] for k in parts)
    return total, parts


def rank_candidates(candidates, edges, img_shape, p=PARAMS):
    kept, rejected = filter_candidates(candidates, edges, img_shape, p)
    for c in kept:
        c["score"], c["score_parts"] = score_candidate(c, p)
    kept.sort(key=lambda d: d["score"], reverse=True)
    return kept, rejected


def select_best(ranked):
    return ranked[0]["box"] if ranked else None


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def evaluate(records, thr=PARAMS["iou_threshold"]):
    """
    records: list of {"name", "gt", "best", "ranked"}
    Selection level : one prediction per image (correct if IoU >= thr)
    Candidate level : every kept candidate is a detection
                      (TP if IoU >= thr, else FP); an image is a miss (FN)
                      if the real plate is not among its candidates.
    """
    sel_tp = 0
    cand_tp = cand_fp = cand_fn = 0
    sel_ious = []

    for r in records:
        v = iou(r["best"], r["gt"]) if r["best"] else 0.0
        sel_ious.append(v)
        if v >= thr:
            sel_tp += 1

        tp = sum(1 for c in r["ranked"] if iou(c["box"], r["gt"]) >= thr)
        cand_tp += tp
        cand_fp += len(r["ranked"]) - tp
        cand_fn += 0 if tp > 0 else 1

    n = len(records)
    return {
        "images": n,
        "iou_threshold": thr,
        "mean_IoU_selected": float(np.mean(sel_ious)) if sel_ious else 0.0,
        "selected_correct": sel_tp,
        "selection_accuracy": sel_tp / n if n else 0.0,
        "candidate_TP": cand_tp,
        "candidate_FP": cand_fp,
        "candidate_FN": cand_fn,
        "candidate_precision": cand_tp / (cand_tp + cand_fp) if (cand_tp + cand_fp) else 0.0,
        "candidate_recall": cand_tp / (cand_tp + cand_fn) if (cand_tp + cand_fn) else 0.0,
        "per_image_IoU": {r["name"]: v for r, v in zip(records, sel_ious)},
    }


def draw_result(img, ranked, best, gt=None):
    """yellow = ranked candidates, blue = ground truth, green = selected plate"""
    out = img.copy()
    for i, c in enumerate(ranked):
        x, y, w, h = c["box"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 255), 1)
        cv2.putText(out, f"#{i + 1} {c['score']:.2f}", (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    if gt is not None:
        x, y, w, h = gt
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 0), 2)
    if best is not None:
        x, y, w, h = best
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 3)
    return out

def annotate_ground_truth(paths, out_json=GT_FILE):
    """Draw the real plate with the mouse on each image, press ENTER."""
    gt = {}
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        img = resize_like_part1(img)
        x, y, w, h = cv2.selectROI(f"Draw plate: {p}", img, showCrosshair=False)
        cv2.destroyAllWindows()
        if w > 0 and h > 0:
            gt[p] = [int(x), int(y), int(w), int(h)]
    with open(out_json, "w") as f:
        json.dump(gt, f, indent=2)
    return gt


def load_ground_truth(path=GT_FILE):
    with open(path) as f:
        return {k: tuple(v) for k, v in json.load(f).items()}

if __name__ == "__main__":

# Images[    ] ********************************************************************

    IMAGES = ['bmw3series_200.jpg', 'images (1).jfif', 'images (2).jfif',
              'images (3).jfif', 'images (4).jfif', 'images (5).jfif',
              'images.jfif']

    os.makedirs(OUT_DIR, exist_ok=True)

    # first run only: draw the real plate on each image (saved to ground_truth.json)
    if not os.path.exists(GT_FILE):
        annotate_ground_truth(IMAGES)
    gt = load_ground_truth()

    records, handoff = [], {}

    for path in IMAGES:
        img = cv2.imread(path)
        if img is None:
            print("Cannot read:", path)
            continue

        candidates, part1_out, gray, enhanced, edges, closed = preprocessing(img)
        resized = resize_like_part1(img)

        ranked, rejected = rank_candidates(candidates, edges, resized.shape)
        best = select_best(ranked)
        handoff[path] = list(best) if best else None

        print(f"\n[{path}] from Part 1: {len(candidates)} | kept by Part 2: {len(ranked)}")
        print("  rejected by Part 2:", rejected)
        for i, c in enumerate(ranked[:5], 1):
            print(f"  #{i} box={c['box']} score={c['score']:.3f}")

        name = os.path.basename(path)
        vis = draw_result(resized, ranked, best, gt.get(path))
        cv2.imwrite(f"{OUT_DIR}/part1_{name}.png", part1_out)
        cv2.imwrite(f"{OUT_DIR}/detected_{name}.png", vis)

        if path in gt:
            records.append({"name": path, "gt": gt[path],
                            "best": best, "ranked": ranked})

    with open(f"{OUT_DIR}/selected_boxes.json", "w") as f:
        json.dump(handoff, f, indent=2)

    if records:
        report = evaluate(records)
        with open(f"{OUT_DIR}/evaluation_report.json", "w") as f:
            json.dump(report, f, indent=2)

        for k, v in report.items():
            if k != "per_image_IoU":
                print(f"{k}: {v}")
        print("per-image IoU:")
        for n_, v in report["per_image_IoU"].items():
            print(f"  {n_}: {v:.3f}")
