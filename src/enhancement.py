import numpy as np
import cv2
from src.analysis import normalized_histogram, estimate_illumination
from src.frequency import remove_periodic_pattern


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

# Applies the enhancement that fits the diagnosed problems.
# Returns the enhanced image and a list describing the steps that were applied.
# Applies the enhancements that fit the diagnosed problems, in a fixed order:
# 1) shadow, 2) contrast / brightness.
# Returns the enhanced image and a list describing the steps that were applied.
def auto_enhance(img, problems):
    result = img
    steps = []
    
    if "salt_pepper" in problems:
        # Remove isolated black/white dots first, so they do not disturb the next steps
        result = median_filter(result, 3)
        steps.append("Median filter (3x3)")
    
    if "periodic_pattern" in problems:
        # Remove the screen pattern first, it comes from the raw photo itself
        result, _ = remove_periodic_pattern(result)
        steps.append("Moire removal (notch filter)")

    if "uneven_lighting" in problems:
        # Remove the shadow first, so the next steps work on evenly lit paper
        result = shading_correction(result)
        steps.append("Shading correction")

    if "low_contrast" in problems:
        # Stretching spreads the narrow intensity range over 0-255 (works better than gamma here)
        result = contrast_stretch(result)
        steps.append("Contrast stretching")
    elif "too_dark" in problems:
        # gamma < 1 brightens the dark areas
        result = gamma_correction(result, 0.5)
        steps.append("Gamma correction (γ = 0.5)")

    if "too_bright" in problems:
        # gamma > 1 darkens the washed-out areas, so the text becomes more visible
        result = gamma_correction(result, 2.5)
        steps.append("Gamma correction (γ = 2.5)")

    if "blurry" in problems or "unreadable_blur" in problems:
        # Sharpen last, after the contrast is fixed
        result = unsharp_masking(result)
        steps.append("Unsharp masking (k = 1.5)")    

    return result, steps

# Histogram equalization (Lecture 3): s_k = (L - 1) * sum of p(r_j) for j = 0..k
# Each intensity level is mapped by the cumulative distribution,
# so the output histogram becomes as flat (evenly spread) as possible.
def histogram_equalization(img):
    p = normalized_histogram(img)              # p(r_k), 256 probabilities
    cdf = np.cumsum(p)                         # running total: p(r_0), p(r_0)+p(r_1), ...
    table = np.uint8(np.round(255 * cdf))      # s_k = 255 * cdf(k)
    return cv2.LUT(img, table)                 # replace every pixel using the table


# Local histogram processing (Lecture 3): CLAHE splits the image into small tiles
# and equalizes each tile separately, so dark and bright regions are enhanced independently.
# clip_limit stops the noise in flat areas from being boosted too much.
def local_equalization(img, clip_limit=2.0, tile_size=8):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    return clahe.apply(img)

# Mean (box) filter (Lecture 4): each pixel becomes the plain average of its k x k neighborhood.
def mean_filter(img, k=5):
    return cv2.blur(img, (k, k))


# Gaussian lowpass filter (Lecture 4): weighted average, closer neighbors get larger weights.
# sigma = 0 lets OpenCV choose sigma from the kernel size.
def gaussian_filter(img, k=5):
    return cv2.GaussianBlur(img, (k, k), 0)


# Median filter (Lecture 4, order-statistic / nonlinear filter):
# each pixel becomes the median of its k x k neighborhood.
# Very good for salt-and-pepper noise, because the extreme values (0 or 255) are not picked as the median.
def median_filter(img, k=5):
    return cv2.medianBlur(img, k)

# Shading correction (Lecture 2, slide 14 and Lecture 4, slide 18): r = f / i
# Dividing the image by its estimated illumination removes the shadow.
# scale=255 maps the paper (where f is about the same as i) back to white.
def shading_correction(img):
    illumination = estimate_illumination(img)
    illumination = np.maximum(illumination, 1)  # avoid division by zero
    return cv2.divide(img, illumination, scale=255)

# Unsharp masking / highboost filtering (Lecture 4, slides 28-29)
# 1) blur the image, 2) mask = original - blurred (only edges and details remain),
# 3) result = original + k * mask. k = 1 -> unsharp masking, k > 1 -> highboost filtering.
def unsharp_masking(img, k=1.5, sigma=2):
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    # original + k * (original - blurred) = (1 + k) * original - k * blurred
    return cv2.addWeighted(img, 1 + k, blurred, -k, 0)