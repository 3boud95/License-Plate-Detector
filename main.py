import cv2
import numpy as np

def man_graycale(image):
    b, g, r = image[: ,: , 0], image[: ,: , 1], image[: ,: , 2] # (rows, columns, channels) R(0), G(1), B(2)
    gray = (0.114 * b + 0.587 * g + 0.299 * r) # that's a given formula for converting RGB to grayscale
    return gray.astype(np.uint8) # openCv uses utf8 for intensity values (0,255)

def preprocessing(img):
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img_blured = cv2.GaussianBlur(img_gray, (3, 3), 0)

    img_edge_detect =cv2.Laplacian(img_blured, cv2.CV_64F, ksize=5)


    return img_edge_detect

image = cv2.imread('bmw3series_200.jpg')
image1 = cv2.imread('images.jfif')
image2 = cv2.imread('images (1).jfif')

# cv2.imshow('Original Image', image)
cv2.imshow('gray Image', man_graycale(image))
cv2.imshow('gray Image1', man_graycale(image1))
cv2.imshow('gray Image2', man_graycale(image2))

cv2.waitKey(0)