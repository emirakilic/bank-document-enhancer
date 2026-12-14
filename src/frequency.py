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