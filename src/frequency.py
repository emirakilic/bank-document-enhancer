import numpy as np
import cv2


# Computes the centered Fourier transform F(u, v) of an image (Lecture 6)
# fftshift moves the zero frequency to the center of the spectrum,
# the same as multiplying f(x, y) by (-1)^(x+y) before the DFT (Lecture 6, slide 29).
def fourier_transform(img):
    F = np.fft.fft2(img.astype(np.float32))
    return np.fft.fftshift(F)


# Makes the spectrum visible as an image.
# |F(u, v)| has a huge range (millions at the center, small values elsewhere),
# so we apply the log transform s = log(1 + r) (Lecture 2, slide 36) and scale the result to 0-255.
def spectrum_image(F):
    magnitude = np.abs(F)                  # Fourier spectrum |F(u, v)| (Lecture 6, slide 32)
    log_magnitude = np.log1p(magnitude)    # log(1 + |F(u, v)|)
    return cv2.normalize(log_magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# Thresholds for finding the bright peaks of a periodic pattern in the spectrum (log scale).
# Chosen by measuring the sample photos: screen.jpg has about 2000 peak pixels, the others 0.
PEAK_DETECT_LIMIT = 1.2    # a point is a peak if it is this much brighter than its surroundings
PEAK_REMOVE_LIMIT = 0.8    # lower limit used when removing, to also catch the weaker parts of the spots
CENTER_RADIUS = 0.03       # the center (low frequencies: paper, shadows, text lines) is never touched


# Shows how much each point of the spectrum stands above its surroundings.
# Peaks of a periodic pattern (like the pixel grid of a screen) stand out clearly.
def peak_map(F):
    L = np.log1p(np.abs(F)).astype(np.float32)   # log spectrum, log(1 + |F(u, v)|)
    h, w = L.shape
    cy, cx = h // 2, w // 2

    # Compare every point with the average of a wide area around it
    peaks = cv2.GaussianBlur(L, (0, 0), 2) - cv2.blur(L, (41, 41))

    # The two axis lines through the center are bright in every photo,
    # so on these lines we compare each point only with its neighbors along the line
    along_row = cv2.blur(L, (5, 1)) - cv2.blur(L, (61, 1))
    along_col = cv2.blur(L, (1, 5)) - cv2.blur(L, (1, 61))
    peaks[cy - 4:cy + 5, :] = along_row[cy - 4:cy + 5, :]
    peaks[:, cx - 4:cx + 5] = along_col[:, cx - 4:cx + 5]

    # Never touch the center of the spectrum
    yy, xx = np.ogrid[:h, :w]
    distance = np.sqrt(((yy - cy) / h) ** 2 + ((xx - cx) / w) ** 2)
    peaks[distance <= CENTER_RADIUS] = 0
    return peaks


# Counts the peak pixels in the spectrum, used to detect a periodic pattern (moire).
def count_periodic_peaks(img):
    F = fourier_transform(img)
    return int((peak_map(F) > PEAK_DETECT_LIMIT).sum())


# Removes a periodic pattern with a notch filter (Lecture 2, slide 28 and Lecture 6, slides 38-39)
# G(u, v) = H(u, v) * F(u, v), then g(x, y) = Real{ IDFT[G(u, v)] }
# H(u, v) is 0 at the peaks and 1 everywhere else.
def remove_periodic_pattern(img):
    F = fourier_transform(img)
    peaks = (peak_map(F) > PEAK_REMOVE_LIMIT).astype(np.uint8)
    peaks = cv2.dilate(peaks, np.ones((11, 11), np.uint8))       # grow the spots so the whole spot is covered

    # Soft edges on the mask, sharp holes in the spectrum would create new ripples in the image
    H = 1.0 - cv2.GaussianBlur(peaks.astype(np.float32), (0, 0), 2)
    H = np.clip(H, 0, 1)

    G = F * H                                                    # element-wise product
    g = np.real(np.fft.ifft2(np.fft.ifftshift(G)))               # undo the centering, inverse DFT, real part
    return np.uint8(np.clip(g, 0, 255)), H