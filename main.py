import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog
import os


def choose_image():
    root = tk.Tk()
    root.withdraw()

    path = filedialog.askopenfilename(
        title="Select Car Image",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.jfif")]
    )

    root.destroy()
    return path


def find_candidates(gray):

    height, width = gray.shape
    image_area = width * height

    candidates = []

    enhanced = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(8, 8)
    ).apply(gray)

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


def main():

    print("===== AUTOMATIC LICENSE PLATE EXTRACTION =====")

    image_path = choose_image()

    if not image_path:
        print("No image selected.")
        return

    image = cv2.imread(image_path)

    if image is None:
        print("Cannot read image.")
        return

    print("Image loaded successfully.")

    detected, plate = detect_plate(image)

    if plate is None:
        print("No reliable plate detected.")
        return

    folder = os.path.dirname(image_path)

    plate_path = os.path.join(
        folder, "extracted_plate.jpg"
    )

    detected_path = os.path.join(
        folder, "detected_plate.jpg"
    )

    cv2.imwrite(plate_path, plate)
    cv2.imwrite(detected_path, detected)

    print("Plate extracted successfully!")
    print("Saved:", plate_path)
    print("Saved:", detected_path)

    cv2.imshow("Original - Detected Plate", detected)
    cv2.imshow("Extracted License Plate", plate)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
