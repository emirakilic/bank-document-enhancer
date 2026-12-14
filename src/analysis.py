import numpy as np
import cv2
from src.frequency import count_periodic_peaks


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
UNEVEN_LIGHT_LIMIT = 60     # illumination difference above this -> shadow / uneven lighting


# Estimates the illumination i(x, y) of the image (Lecture 1, image formation model f = i * r)
# The text covers only a small part of the page, so a large median filter removes it
# and leaves only the brightness of the paper. A Gaussian blur then makes it smooth.
# Done on a 4x smaller copy for speed: illumination changes slowly, so no detail is lost.
def estimate_illumination(img):
    h, w = img.shape
    small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    background = cv2.medianBlur(small, 31)
    background = cv2.GaussianBlur(background, (0, 0), 8)
    return cv2.resize(background, (w, h), interpolation=cv2.INTER_LINEAR)


# Computes basic statistics of a grayscale image (Lecture 2, slides 29-30)
# mean      : average intensity -> how bright the image is
# std       : standard deviation of the intensities
# p1/p99    : 1st and 99th percentiles, the darkest and brightest values ignoring extreme pixels
# range     : p99 - p1, how widely the intensities are spread -> how much contrast the image has
# unevenness: difference between the brightest and darkest parts of the illumination -> shadows
def image_statistics(img):
    p1, p99 = np.percentile(img, [1, 99])
    illumination = estimate_illumination(img)
    i5, i95 = np.percentile(illumination, [5, 95])
    return {
        "mean": float(img.mean()),
        "std": float(img.std()),
        "p1": float(p1),
        "p99": float(p99),
        "range": float(p99 - p1),
        "unevenness": float(i95 - i5),
        "sharpness": sharpness_score(img),
        "periodic_peaks": count_periodic_peaks(img),
        "impulse_noise": impulse_noise_percent(img),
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


# Decides whether the page has a shadow or uneven lighting.
def diagnose_lighting(stats):
    if stats["unevenness"] > UNEVEN_LIGHT_LIMIT:
        return ["uneven_lighting"]
    return []

BLUR_LIMIT = 150         # sharpness below this -> blurry, sharpening is applied
UNREADABLE_LIMIT = 50    # sharpness below this -> too blurry to fix, the user must retake the photo


# Measures how sharp the image is with the variance of the Laplacian (Lecture 4, second derivative).
# The Laplacian responds strongly at edges: a sharp photo has many strong edges -> high variance,
# a blurry photo has soft edges -> low variance.
# Two preparation steps make the score fair:
#  - resize to 1000 px width, so photos of different sizes give comparable scores
#  - stretch the contrast first, otherwise a dark (low contrast) photo would look "blurry"
def sharpness_score(img):
    h, w = img.shape
    small = cv2.resize(img, (1000, int(h * 1000 / w)), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32)
    low, high = np.percentile(small, [1, 99])
    if high > low:
        small = np.clip((small - low) * 255.0 / (high - low), 0, 255)
    laplacian = cv2.Laplacian(small, cv2.CV_64F)
    return float(laplacian.var())


# Decides whether the photo is blurry, and whether it is too blurry to be fixed.
def diagnose_sharpness(stats):
    if stats["sharpness"] < UNREADABLE_LIMIT:
        return ["unreadable_blur"]
    if stats["sharpness"] < BLUR_LIMIT:
        return ["blurry"]
    return []

PERIODIC_PEAK_LIMIT = 100   # more peak pixels than this in the spectrum -> periodic pattern (moire)


# Decides whether the photo has a periodic pattern (moire), for example a photo of a screen.
def diagnose_pattern(stats):
    if stats["periodic_peaks"] > PERIODIC_PEAK_LIMIT:
        return ["periodic_pattern"]
    return []

IMPULSE_NOISE_LIMIT = 0.5   # more than this percent of isolated black/white dots -> salt-and-pepper noise


# Measures salt-and-pepper (impulse) noise as a percentage of the pixels.
# A pixel counts as noise if it is almost black or almost white (an extreme value)
# AND very different from the median of its 3x3 neighborhood (an isolated dot).
def impulse_noise_percent(img):
    median = cv2.medianBlur(img, 3)
    difference = cv2.absdiff(img, median)
    isolated = difference > 50
    extreme = (img <= 10) | (img >= 245)
    return float((isolated & extreme).mean() * 100)


# Decides whether the photo has salt-and-pepper noise.
def diagnose_noise(stats):
    if stats["impulse_noise"] > IMPULSE_NOISE_LIMIT:
        return ["salt_pepper"]
    return []


# Final decision for the bank: can the photo be accepted after the enhancement?
# Every problem can be fixed except a photo that is too blurry, that one must be retaken.
def final_verdict(problems):
    if "unreadable_blur" in problems:
        return "retake"
    return "accepted"