import cv2
import numpy as np

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog

def choose_image():
    root = tk.Tk()
    root.withdraw()

    path = filedialog.askopenfilename(
        title="Select Car Image",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.jfif")]
    )

    root.destroy()
    return path

def man_sobel(image, threshold=80):
    gx_mask = np.array([ # creates the sobel horizontal mask
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ])

    gy_mask = np.array([ # creates the sobel vertical mask
        [-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]
    ])

    padded = np.pad(image, 1, mode="edge") # adds padding to the boarders by replicating the edge values

    gx = np.zeros_like(image, dtype=np.float32) # creates an empty array for the horizontal gradient
    gy = np.zeros_like(image, dtype=np.float32) # creates an empty array for the vertical gradient

    # convolution operation
    for i in range(3):
        for j in range(3):
            region = padded[i:i + image.shape[0], j:j + image.shape[1]] # extracts the region of interest from the padded image

            gx += region * gx_mask[i, j]
            gy += region * gy_mask[i, j]

    magnitude = np.sqrt(gx**2 + gy**2) # calculates the magnitude of the gradient
    magnitude = np.clip(magnitude, 0, 255) # clips the values to the range [0, 255]

    edges = np.where(magnitude > threshold, 255, 0) # applies a threshold to the magnitude to create a binary edge map

    return edges.astype(np.uint8) # converts the edges to uint8 format for display

def man_graycale(image):
    b, g, r = image[: ,: , 0], image[: ,: , 1], image[: ,: , 2] # (rows, columns, channels) R(0), G(1), B(2)
    gray = (0.114 * b + 0.587 * g + 0.299 * r) # that's a given formula for converting RGB to grayscale
    return gray.astype(np.uint8) # openCv uses utf8 for intensity values (0,255)


def preprocessing(img):

    height, width = img.shape[:2] # gets the height and width of the image

    if width > 1000: # adjusts image dimensions if it is greater than 1000 pixels
        scale = width / 1000
        img = cv2.resize(img, (int(width/scale), int(height/scale)))

    output = img.copy() # creates a copy of the image to avoid modifying the original

    img_gray = man_graycale(img) # convert to grayscale using our custom function

    img_blured = cv2.bilateralFilter(img_gray, 9, 75, 75) # uses Gaussian blur to reduce noise and detail in the image

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) # creates a CLAHE object for contrast limited adaptive histogram equalization
    enhanced = clahe.apply(img_blured) # applies CLAHE to the blurred grayscale image

    edge = man_sobel(enhanced, threshold=80) # applies our custom Sobel edge detection to the enhanced image

    return edge, output

def find_candidates(img):

    edge, output = preprocessing(img) # do the preprocessing steps on the image

    height, width = edge.shape[:2]  # get height and width of the preprocessed image
    img_area = height * width  # calculate area of the closed image

    min_width = 30
    min_height = 8

    min_area_ratio = 0.001
    max_area_ratio = 0.15

    min_aspect_ratio = 1.8
    max_aspect_ratio = 10.0

    rejected = {
        "dimensions": 0,
        "area_ratio": 0,
        "aspect_ratio": 0
    }

    contours, _ = cv2.findContours(edge, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)  # finds contours in the preprocessed image
    print("\nTotal contours:", len(contours))

    candidates = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour) # get bounding rectangle for each contour

        area = float(w * h) # calculate area of the bounding rectangle

        if h == 0:
            continue  # skip this contour if height is zero to avoid division by zero

        aspect_ratio = w / float(h) # calculate aspect ratio of the bounding rectangle
        area_ratio = area / float(img_area) # calculates the ratio of candidate area relative to photo
        contour_area = cv2.contourArea(contour) # calculate area of the contour
        rectangularity = contour_area / float(area) # calculates how much of a retangle is this shape

        hull = cv2.convexHull(contour) # calculates how convex the shape is
        hull_area = cv2.contourArea(hull) # calculates the area of the convex hull

        # is it solid or convex?
        solidity = (contour_area / hull_area
                    if hull_area > 0
                    else 0)

        # Thresholding
        roi = edge[y:y + h, x:x + w]
        edge_density = np.count_nonzero(roi) / float(w * h)

        # --- filtersss ---
        # minimum dimensions
        if w < min_width or h < min_height:
            rejected["dimensions"] += 1
            continue

        if not (min_area_ratio <= area_ratio <= max_area_ratio):
            rejected["area_ratio"] += 1
            continue

        if not (min_aspect_ratio <= aspect_ratio <= max_aspect_ratio):
            rejected["aspect_ratio"] += 1
            continue

        if rectangularity < 0.35:
            continue

        if solidity < 0.50:
            continue

        candidates.append({
            "box": (x, y, w, h),
            "area": area,
            "aspect_ratio": aspect_ratio,
            "rectangularity": rectangularity,
            "solidity": solidity,
            "edge_density": edge_density
        })

    print("Accepted candidates:", len(candidates))
    print("-------------------------------------------------")

    return output, candidates, edge

def filter_candidates(img, output, candidates, edge):
    # Convert the resized original image to grayscale
    gray = man_graycale(output)

    filtered = []
    # loop through candidates and filter them based on character score
    for candidate in candidates:
        x, y, w, h = candidate["box"]

        # Extract candidate from grayscale image
        candidate_crop = gray[y:y + h, x:x + w]

        # Convert candidate to binary
        binary = cv2.adaptiveThreshold(candidate_crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10)

        # Calculate character score
        score = character_score(binary)

        if score >= 5:
            candidate["character_score"] = score

            filtered.append(candidate)

    return filtered, output

def character_score(binary_crop):
    num_labels, labels, stats, centroids = \
        cv2.connectedComponentsWithStats(binary_crop, 8)

    valid_chars = []

    h, w = binary_crop.shape

    for i in range(1, num_labels):
        x, y, cw, ch, area = stats[i]

        if ch == 0:
            continue  # skip this component if height is zero to avoid division by zero

        aspect = cw / ch

        if (
            0.15 <= aspect <= 0.9
            and ch >= h * 0.35
            and ch <= h * 0.95
            and area >= 10
        ):
            valid_chars.append((x, y, cw, ch))

    return len(valid_chars)

def merge_boxes(box1, box2):

    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    x = min(x1, x2)
    y = min(y1, y2)

    x_max = max(x1 + w1, x2 + w2)
    y_max = max(y1 + h1, y2 + h2)

    w = x_max - x
    h = y_max - y

    return (x, y, w, h)

def remove_duplicates(candidates):

    candidates = sorted(
        candidates,
        key=lambda item: item["character_score"],
        reverse=True
    )

    selected = []

    for candidate in candidates:

        duplicate = False

        for selected_candidate in selected:

            x, y, w, h = candidate["box"]
            ox, oy, ow, oh = selected_candidate["box"]

            ix = max(0, min(x+w, ox+ow) - max(x, ox))
            iy = max(0, min(y+h, oy+oh) - max(y, oy))

            intersection = ix * iy

            smaller_area = min(w*h, ow*oh)

            containment = (
                intersection / smaller_area
                if smaller_area > 0 else 0
            )

            if containment > 0.85:

                selected_candidate["box"] = merge_boxes(
                    selected_candidate["box"],
                    candidate["box"]
                )

                duplicate = True
                break

        if not duplicate:
            selected.append(candidate)

    return selected

def select_best_candidate(candidates):

    if not candidates:
        return None

    best_candidate = max(
        candidates,
        key=lambda c: (
            c["character_score"],
            -c["box"][2] * c["box"][3]
        )
    )

    return best_candidate

def extract_plate(image, candidate, padding=0.15):

    x, y, w, h = candidate["box"]

    pad_x = int(w * padding)
    pad_y = int(h * padding)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)

    x2 = min(image.shape[1], x + w + pad_x)
    y2 = min(image.shape[0], y + h + pad_y)

    return image[y1:y2, x1:x2]

def order_points(points):

    points = np.asarray(points, dtype="float32")

    ordered = np.zeros((4, 2), dtype="float32")

    s = points.sum(axis=1)
    diff = np.diff(points, axis=1)

    ordered[0] = points[np.argmin(s)]       # Top-left
    ordered[1] = points[np.argmin(diff)]    # Top-right
    ordered[2] = points[np.argmax(s)]       # Bottom-right
    ordered[3] = points[np.argmax(diff)]    # Bottom-left

    return ordered

def estimate_corners(plate):

    gray = man_graycale(plate)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 50, 150)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (18, 5)
    )

    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    plate_area = plate.shape[0] * plate.shape[1]

    best_corners = None
    best_score = -1

    debug = plate.copy()

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < plate_area * 0.15:
            continue

        perimeter = cv2.arcLength(contour, True)

        for epsilon_factor in [0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05]:

            approx = cv2.approxPolyDP(
                contour,
                epsilon_factor * perimeter,
                True
            )

            if len(approx) != 4:
                continue

            corners = order_points(
                approx.reshape(4, 2)
            )

            right_top = corners[1]
            right_bottom = corners[2]

            print("Right top:", right_top)
            print("Right bottom:", right_bottom)

            if not cv2.isContourConvex(approx):
                continue

            width = (
                np.linalg.norm(corners[1] - corners[0]) +
                np.linalg.norm(corners[2] - corners[3])
            ) / 2

            height = (
                np.linalg.norm(corners[3] - corners[0]) +
                np.linalg.norm(corners[2] - corners[1])
            ) / 2

            if height == 0:
                continue

            ratio = width / height

            if not 2.0 <= ratio <= 6.0:
                continue

            area_score = area / plate_area

            score = area_score

            if score > best_score:
                best_score = score
                best_corners = corners

    if best_corners is not None:

        for i, point in enumerate(best_corners):
            x, y = point.astype(int)

            cv2.circle(debug, (x, y), 4, (0, 0, 255), -1)
            cv2.putText(
                debug, str(i), (x + 5, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (0, 0, 255), 1
            )

        cv2.polylines(
            debug,
            [best_corners.astype(np.int32)],
            True,
            (0, 255, 0),
            2
        )

    return best_corners

def perspective_transform(plate, corners):

    if corners is None:
        return None

    h, w = 130, 400

    destination = np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(
        corners,
        destination
    )

    corrected = cv2.warpPerspective(
        plate,
        matrix,
        (w, h)
    )

    return corrected

def find_plate(image):

    resized_img, candidates, edge = find_candidates(image)

    filtered, _ = filter_candidates(
        resized_img, resized_img, candidates, edge
    )

    final_candidates = remove_duplicates(filtered)

    best_candidate = select_best_candidate(final_candidates)

    if best_candidate is None:
        print("No license plate detected.")
        return None, None, None

    x, y, w, h = best_candidate["box"]

    # Image 1: Car with bounding box
    final_output = resized_img.copy()

    cv2.rectangle(
        final_output,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    # Image 2: Extracted plate
    plate = extract_plate(resized_img, best_candidate)

    # Estimate corners
    corners = estimate_corners(plate)
    print("detected corners:", corners)

    if corners is not None:

        # Draw estimated corners for debugging
        corner_debug = plate.copy()

        for point in corners:
            cv2.circle(
                corner_debug,
                tuple(point.astype(int)),
                5,
                (0, 0, 255),
                -1
            )

        # Image 3: Perspective-corrected plate
        corrected = perspective_transform(plate, corners)

    else:
        print("Could not estimate plate corners.")
        corrected = None

    cv2.imshow("Car - Detected Plate", final_output)
    cv2.imshow("Extracted Plate", corrected)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return final_output, plate, corrected


image_path = choose_image()

if not image_path:

    print("No image selected.")

else:

    image = cv2.imread(image_path)

    if image is None:

        print("Cannot read image.")

    else:

        print("Image loaded successfully.")

        final_output, plate, corrected = find_plate(image)