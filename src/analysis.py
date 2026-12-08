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

# Thresholds for the diagnosis.
# These values were chosen by measuring the sample photos in the samples/ folder.
DARK_MEAN_LIMIT = 90        # mean below this -> image is too dark
BRIGHT_MEAN_LIMIT = 220     # mean above this -> image is too bright
LOW_CONTRAST_LIMIT = 120    # intensity range below this -> low contrast


# Computes basic statistics of a grayscale image (Lecture 2, slides 29-30)
# mean  : average intensity -> how bright the image is
# std   : standard deviation of the intensities
# p1/p99: 1st and 99th percentiles, the darkest and brightest values ignoring extreme pixels
# range : p99 - p1, how widely the intensities are spread -> how much contrast the image has
def image_statistics(img):
    p1, p99 = np.percentile(img, [1, 99])
    return {
        "mean": float(img.mean()),
        "std": float(img.std()),
        "p1": float(p1),
        "p99": float(p99),
        "range": float(p99 - p1),
    }


# Decides which brightness and contrast problems the image has.
# Returns a list of problem codes, an empty list means no problem was found.
def diagnose_brightness_contrast(stats):
    problems = []
    if stats["mean"] < DARK_MEAN_LIMIT:
        problems.append("too_dark")
    elif stats["mean"] > BRIGHT_MEAN_LIMIT:
        problems.append("too_bright")
    if stats["range"] < LOW_CONTRAST_LIMIT:
        problems.append("low_contrast")
    return problems