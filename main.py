import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog
import imutils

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

    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # convert to grayscale using our custom function

    img_blured = cv2.bilateralFilter(img_gray, 11, 17, 17) # uses Gaussian blur to reduce noise and detail in the image

    # applies our custom Sobel edge detection to the enhanced image
    edges = cv2.Canny(img_blured, 30, 200) # applies Canny edge detection to the enhanced image(better than Sobel)

    cv2.imshow("edges", edges)


    keypoints = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE) # finds contours in the closed image
    contours = imutils.grab_contours(keypoints) # grabs the contours from the keypoints
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10] # sorts the contours by area and keeps the top 10

    location = None

    for contour in contours:
        approx = cv2.approxPolyDP(contour, 10, True)

        if len(approx) == 4: # if the contour has 4 points, it is likely a rectangle
            location = approx
            break

        mask = np.zeros(img_gray.shape, dtype=np.uint8) # create a mask for the contour
        new_img = cv2.drawContours(mask, [contour], 0, 255, -1) # draw the contour on the mask
        new_img = cv2.bitwise_and(img, img, mask=mask) # apply the mask to the image

        cv2.imshow("Contour", new_img)


image_path = choose_image()

if not image_path:
    print("No image selected.")

image = cv2.imread(image_path)

if image is None:
    print("Cannot read image.")

print("Image loaded successfully.")

candidates = preprocessing(image)

cv2.waitKey(0)