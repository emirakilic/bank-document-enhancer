import numpy as np
import cv2


# Negative transformation: s = (L - 1) - r  (Lecture 2, slide 35)
# Dark pixels become bright and bright pixels become dark.
def negative(img):
    return 255 - img


# Power-law (gamma) transformation: s = c * r^gamma  (Lecture 2, slides 37-41)
# gamma < 1 makes dark images brighter, gamma > 1 makes bright images darker.
def gamma_correction(img, gamma):
    # Build a look-up table with 256 entries: one output value for each input value 0-255
    r = np.arange(256) / 255.0           # input levels scaled to [0, 1]
    s = np.power(r, gamma)               # s = r^gamma (c = 1)
    table = np.uint8(np.round(s * 255))  # scaled back to [0, 255]
    # Replace every pixel with its value from the table
    return cv2.LUT(img, table)


# Contrast stretching with min-max scaling: s = 255 * (r - r_min) / (r_max - r_min)  (Lecture 2, slide 15)
# The darkest pixels become 0, the brightest become 255, the rest are spread linearly between them.
# The 1st and 99th percentiles are used instead of the exact min and max,
# so that a few extreme pixels cannot block the stretching.
def contrast_stretch(img, low_percent=1, high_percent=99):
    low = np.percentile(img, low_percent)
    high = np.percentile(img, high_percent)
    if high <= low:
        # All pixels have (almost) the same value, nothing to stretch
        return img.copy()
    stretched = (img.astype(np.float32) - low) * 255.0 / (high - low)
    return np.uint8(np.clip(stretched, 0, 255))