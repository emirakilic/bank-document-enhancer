import numpy as np


# Computes the histogram of a grayscale image: h(r_k) = n_k
# Returns an array of 256 values, one for each intensity level (0-255).
# Each value is the number of pixels with that intensity.
def compute_histogram(img):
    # Flatten the 2D image into a 1D array, pixel positions do not matter for the histogram
    # Then count how many times each value from 0 to 255 appears
    hist = np.bincount(img.ravel(), minlength=256)
    return hist


# Computes the normalized histogram: p(r_k) = n_k / MN  (Lecture 3)
# Each value becomes the probability of that intensity level, and all values sum to 1.
def normalized_histogram(img):
    hist = compute_histogram(img)
    # img.size is the total number of pixels (M x N)
    return hist / img.size