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

def man_sobel_x(image, threshold=80):

    gx_mask = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ])

    padded = np.pad(image, 1, mode="edge")

    gx = np.zeros_like(image, dtype=np.float32)

    for i in range(3):
        for j in range(3):

            region = padded[
                i:i + image.shape[0],
                j:j + image.shape[1]
            ]

            gx += region * gx_mask[i, j]

    edges = np.where(np.abs(gx) > threshold, 255, 0)

    return edges.astype(np.uint8)

def man_graycale(image):
    b, g, r = image[: ,: , 0], image[: ,: , 1], image[: ,: , 2] # (rows, columns, channels) R(0), G(1), B(2)
    gray = (0.114 * b + 0.587 * g + 0.299 * r) # that's a given formula for converting RGB to grayscale
    return gray.astype(np.uint8) # openCv uses utf8 for intensity values (0,255)


def preprocessing(img):

    height, width = img.shape[:2] # gets the height and width of the image

    if width > 1000: # adjusts image dimensions if it is greater than 1000 pixels
        scale = width / 1000
        img = cv2.resize(img, (int(width/scale), int(height/scale)))

    img_gray = man_graycale(img) # convert to grayscale using our custom function

    img_blured = cv2.bilateralFilter(img_gray, 9, 75, 75) # uses Gaussian blur to reduce noise and detail in the image

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) # creates a CLAHE object for contrast limited adaptive histogram equalization
    enhanced = clahe.apply(img_blured) # applies CLAHE to the blurred grayscale image

    # applies our custom Sobel edge detection to the enhanced image
    edges = cv2.Canny(enhanced, threshold1=50, threshold2=150) # applies Canny edge detection to the enhanced image(better than Sobel)

    cv2.imshow("edges", edges)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3)) # creates a rectangular structuring element for morphological operations
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel) # applies morphological closing to the enhanced image to close small holes in the edges

    return closed

def find_candidates(img):
    height, width = img.shape
    image_area = width * height

    candidates = []

    enhanced = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(8, 8)
    ).apply(img)

    blurred = cv2.bilateralFilter(
        enhanced, 9, 75, 75
    )

    # Different image processing methods
    blackhat_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (17, 5)
    )

    blackhat = cv2.morphologyEx(
        blurred,
        cv2.MORPH_BLACKHAT,
        blackhat_kernel
    )

    gradient = cv2.Sobel(
        blackhat, cv2.CV_32F, 1, 0, ksize=3
    )

    gradient = np.abs(gradient)

    if gradient.max() > 0:
        gradient = (
                gradient / gradient.max() * 255
        ).astype(np.uint8)

    _, threshold1 = cv2.threshold(
        gradient, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    threshold2 = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 5
    )

    edges = cv2.Canny(blurred, 50, 150)

    # Different closing kernels
    masks = [threshold1, threshold2, edges]

    for mask in masks:

        for kernel_size in [(5, 3), (9, 3), (15, 5)]:

            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, kernel_size
            )

            processed = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                kernel,
                iterations=2
            )

            contours, _ = cv2.findContours(
                processed,
                cv2.RETR_LIST,
                cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:

                x, y, w, h = cv2.boundingRect(contour)

                area = w * h

                if h == 0:
                    continue

                ratio = w / float(h)

                # Accept square and rectangular plates
                if not (0.85 <= ratio <= 6.5):
                    continue

                if area < image_area * 0.0004:
                    continue

                if area > image_area * 0.12:
                    continue

                if w < 35 or h < 15:
                    continue

                candidates.append((x, y, w, h))

    return candidates, enhanced

def calculate_plate_score(gray, box):

    x, y, w, h = box

    roi = gray[y:y+h, x:x+w]

    if roi.size == 0:
        return 0

    # Normalize candidate
    roi = cv2.resize(
        roi, (200, 80)
    )

    # Contrast
    contrast = np.std(roi) / 80.0
    contrast = min(contrast, 1.0)

    # Detect edges
    edges = cv2.Canny(roi, 60, 160)

    # Vertical projection:
    # Plate characters normally create multiple vertical edges.
    vertical_projection = np.sum(
        edges > 0, axis=0
    )

    active_columns = np.sum(
        vertical_projection > 10
    )

    vertical_score = min(
        active_columns / 80.0, 1.0
    )

    # Count separate vertical edge groups
    active = (vertical_projection > 10).astype(np.uint8)

    groups = 0
    inside_group = False

    for value in active:

        if value and not inside_group:
            groups += 1
            inside_group = True

        elif not value:
            inside_group = False

    character_score = min(
        groups / 12.0, 1.0
    )

    # Horizontal edge distribution
    horizontal_projection = np.sum(
        edges > 0, axis=1
    )

    horizontal_score = min(
        np.count_nonzero(
            horizontal_projection > 20
        ) / 20.0, 1.0
    )

    # Check dark and bright regions
    dark_pixels = np.mean(roi < 100)
    bright_pixels = np.mean(roi > 150)

    color_score = min(
        (dark_pixels + bright_pixels) * 1.5,
        1.0
    )

    # Aspect ratio: square plates are allowed
    ratio = w / float(h)

    if ratio < 1.5:
        shape_score = 0.85
    elif ratio <= 5.5:
        shape_score = 1.0
    else:
        shape_score = 0.65

    # Final score
    score = (
        vertical_score * 0.25
        + character_score * 0.30
        + horizontal_score * 0.10
        + contrast * 0.15
        + color_score * 0.10
        + shape_score * 0.10
    )

    return score


def remove_duplicates(results):

    results.sort(
        key=lambda item: item[0],
        reverse=True
    )

    selected = []

    for score, box in results:

        x, y, w, h = box

        duplicate = False

        for old_score, old_box in selected:

            ox, oy, ow, oh = old_box

            ix = max(
                0, min(x+w, ox+ow) - max(x, ox)
            )

            iy = max(
                0, min(y+h, oy+oh) - max(y, oy)
            )

            intersection = ix * iy

            union = w*h + ow*oh - intersection

            iou = intersection / union if union else 0

            if iou > 0.45:
                duplicate = True
                break

        if not duplicate:
            selected.append((score, box))

    return selected


def detect_plate(image):

    height, width = image.shape[:2]

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    candidates, enhanced = find_candidates(gray)

    results = []

    for box in candidates:

        score = calculate_plate_score(
            enhanced, box
        )

        results.append((score, box))

    if not results:
        return None, None

    results = remove_duplicates(results)

    # Choose the highest scoring candidate
    best_score, best_box = results[0]

    print("Best candidate score:", round(best_score, 3))

    # Reject uncertain results
    if best_score < 0.48:
        return None, None

    x, y, w, h = best_box

    # Add margin
    margin_x = int(w * 0.05)
    margin_y = int(h * 0.10)

    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)

    x2 = min(width, x + w + margin_x)
    y2 = min(height, y + h + margin_y)

    plate = image[y1:y2, x1:x2].copy()

    output = image.copy()

    cv2.rectangle(
        output,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        3
    )

    cv2.putText(
        output,
        "LICENSE PLATE",
        (x1, max(y1 - 10, 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    return output, plate

image_path = choose_image()

if not image_path:
    print("No image selected.")

image = cv2.imread(image_path)

if image is None:
    print("Cannot read image.")

print("Image loaded successfully.")

candidates, output = detect_plate(image)

cv2.imshow("Original Image", image)
cv2.imshow("Detected Candidates", output)

cv2.waitKey(0)