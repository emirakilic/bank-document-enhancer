import numpy as np


# Adds salt-and-pepper noise: a random fraction of pixels becomes pure black (0) or pure white (255).
# Only used for testing the filters, our sample photos do not contain this kind of noise.
def add_salt_pepper(img, amount=0.05):
    noisy = img.copy()
    rng = np.random.default_rng(seed=0)      # fixed seed -> same noise on every rerun
    mask = rng.random(img.shape)             # a random number between 0 and 1 for every pixel
    noisy[mask < amount / 2] = 0             # "pepper": black pixels
    noisy[mask > 1 - amount / 2] = 255       # "salt": white pixels
    return noisy


# Adds Gaussian noise: every pixel gets a small random value (mean 0, standard deviation sigma).
def add_gaussian_noise(img, sigma=15):
    rng = np.random.default_rng(seed=0)
    noise = rng.normal(0, sigma, img.shape)
    noisy = img.astype(np.float32) + noise
    return np.uint8(np.clip(noisy, 0, 255))