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

    height, width = img.shape[:2]  # get height and width of the preprocessed image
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


        print(
            f"Box: {(x, y, w, h)} | "
            f"Area: {area} | "
            f"Ratio: {aspect_ratio:.2f} | "
            f"Rectangularity: {rectangularity:.2f}",
            f"Solidity: {solidity:.2f} | "
            f"Edge density: {edge_density:.2f}"
        )

        # Draw every contour's bounding box in red
        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            1
        )


        candidates.append({
            "box": (x, y, w, h),
            "area": area,
            "aspect_ratio": aspect_ratio,
            "rectangularity": rectangularity,
            "solidity": solidity,
            "edge_density": edge_density
        })

        # Accepted candidates in green
        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    print("\nRejected candidates:", rejected)
    print("Accepted candidates:", len(candidates))
    print("-------------------------------------------------")

    return candidates, output


image_path = choose_image()

if not image_path:
    print("No image selected.")

image = cv2.imread(image_path)

if image is None:
    print("Cannot read image.")

print("Image loaded successfully.")

candidates, output = find_candidates(image)

cv2.imshow("Detected Candidates", output)

cv2.waitKey(0)