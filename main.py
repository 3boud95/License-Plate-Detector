import cv2
import numpy as np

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

    h_cont = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) # creates a CLAHE object for contrast limited adaptive histogram equalization
    enhanced = h_cont.apply(img_blured) # applies CLAHE to the blurred grayscale image

    # edges = cv2.Canny(enhanced, threshold1=50, threshold2=150) # applies Canny edge detection to the enhanced image(better than Sobel)
    edges = man_sobel(enhanced) # applies our custom Sobel edge detection to the enhanced image



image = cv2.imread('images (1).jfif')


cv2.waitKey(0)