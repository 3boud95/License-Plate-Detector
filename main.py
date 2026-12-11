import cv2
import numpy as np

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

def preprocessing(img):

    height, width = img.shape[:2] # gets the height and width of the image

    if width > 1000: # adjusts image dimensions if it is greater than 1000 pixels
        scale = width / 1000
        img = cv2.resize(img, (int(width/scale), int(height/scale)))

    img_gray = man_graycale(img) # convert to grayscale using our custom function

    img_blured = cv2.GaussianBlur(img_gray, (3, 3), 0) # uses Gaussian blur to reduce noise and detail in the image

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) # creates a CLAHE object for contrast limited adaptive histogram equalization
    enhanced = clahe.apply(img_blured) # applies CLAHE to the blurred grayscale image

    # edges = cv2.Canny(enhanced, threshold1=50, threshold2=150) # applies Canny edge detection to the enhanced image(better than Sobel)
    edges = man_sobel_x(enhanced) # applies our custom Sobel edge detection to the enhanced image

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3)) # creates a rectangular structuring element for morphological operations
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel) # applies morphological closing to the enhanced image to close small holes in the edges

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) # finds contours in the closed image

    output = img.copy()  # create a copy of the original image for output

    height, width = closed.shape[:2]  # get height and width of the closed image
    img_area = height * width  # calculate area of the closed image

    print("\nTotal contours:", len(contours))

    min_width = 30
    min_height = 8

    min_area_ratio = 0.001
    max_area_ratio = 0.15

    min_aspect_ratio = 1.5
    max_aspect_ratio = 6.0

    rejected = {
        "dimensions": 0,
        "area_ratio": 0,
        "aspect_ratio": 0
    }

    candidates = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour) # get bounding rectangle for each contour

        area = w * h # calculate area of the bounding rectangle

        if h == 0:
            continue  # skip this contour if height is zero to avoid division by zero

        aspect_ratio = w / float(h)

        contour_area = cv2.contourArea(contour)
        rectangularity = contour_area / float(area)

        area_ratio = area / float(img_area)

        print(
            f"Box: {(x, y, w, h)} | "
            f"Area: {area} | "
            f"Ratio: {aspect_ratio:.2f} | "
            f"Rectangularity: {rectangularity:.2f}"
        )

        # Draw every contour's bounding box in red
        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            1
        )

        # Apply filters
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

    return candidates, output, img_gray, enhanced, edges, closed

image = cv2.imread('bmw3series_200.jpg')
image1 = cv2.imread('images (1).jfif')
image2 = cv2.imread('images (2).jfif')
image3 = cv2.imread('images (3).jfif')
image4 = cv2.imread('images (4).jfif')
image5 = cv2.imread('images (5).jfif')
image6 = cv2.imread('images.jfif')

candidates, output, gray, enhanced, edges, closed = preprocessing(image)
candidates1, output1, gray1, enhanced1, edges1, closed1 = preprocessing(image1)
candidates2, output2, gray2, enhanced2, edges2, closed2 = preprocessing(image2)
candidates3, output3, gray3, enhanced3, edges3, closed3 = preprocessing(image3)
candidates4, output4, gray4, enhanced4, edges4, closed4 = preprocessing(image4)
candidates5, output5, gray5, enhanced5, edges5, closed5 = preprocessing(image5)
candidates6, output6, gray6, enhanced6, edges6, closed6 = preprocessing(image6)

cv2.imshow("Candidates", output)

cv2.imshow("Candidates2", output2)

cv2.imshow("Candidates3", output3)

cv2.imshow("Candidates4", output4)

cv2.imshow("Candidates5", output5)

cv2.imshow("Candidates6", output6)

cv2.waitKey(0)