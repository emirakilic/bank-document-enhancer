import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.analysis import (
    normalized_histogram, image_statistics, estimate_illumination,
    diagnose_brightness_contrast, diagnose_lighting, diagnose_sharpness, diagnose_pattern,
)
from src.enhancement import (
    negative, gamma_correction, contrast_stretch, auto_enhance,
    histogram_equalization, local_equalization,
    mean_filter, gaussian_filter, median_filter,
    shading_correction, unsharp_masking,
)
from src.frequency import fourier_transform, spectrum_image, remove_periodic_pattern
from src.noise import add_salt_pepper, add_gaussian_noise


# Explanations shown to the user for each problem code
PROBLEM_MESSAGES = {
    "too_dark": "The image is too dark (mean intensity is low).",
    "too_bright": "The image is too bright / washed out (mean intensity is high).",
    "low_contrast": "The image has low contrast (intensities are squeezed into a narrow range).",
    "uneven_lighting": "Uneven lighting / shadow detected (the paper brightness changes across the page).",
    "blurry": "The image is blurry (weak edges). Sharpening will be applied.",
    "unreadable_blur": "The image is too blurry to be fixed. Please retake the photo.",
    "periodic_pattern": "A periodic pattern (moire) was found, for example a photo of a screen.",
}


# Draws the normalized histogram of an image and shows it on the page
def show_histogram(img, title):
    p = normalized_histogram(img)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(range(256), p, width=1.0, color="gray")
    ax.set_xlim(0, 255)
    ax.set_xlabel("Intensity level (r_k)")
    ax.set_ylabel("p(r_k)")
    ax.set_title(title)
    st.pyplot(fig)
    plt.close(fig)  # free the memory used by the figure


# Page title and short description of the project
st.title("Bank Document Enhancer")
st.write("Quality check and enhancement for mobile banking document photos")

# Sidebar: the user chooses which enhancement to apply
st.sidebar.header("Enhancement")
method = st.sidebar.selectbox(
    "Method", ["Automatic", "None", "Gamma correction", "Contrast stretching",
               "Histogram equalization", "Local equalization (CLAHE)",
               "Shading correction", "Unsharp masking", "Moire removal (notch filter)",
               "Mean filter (box)", "Gaussian filter", "Median filter", "Negative"]
)
gamma = 1.0
if method == "Gamma correction":
    gamma = st.sidebar.slider("Gamma (γ)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)

# Kernel size for the smoothing filters (must be odd: 3, 5, 7, ...)
ksize = 5
if method in ["Mean filter (box)", "Gaussian filter", "Median filter"]:
    ksize = st.sidebar.slider("Kernel size (k x k)", min_value=3, max_value=15, value=5, step=2)

# Strength of the sharpening: k = 1 is unsharp masking, k > 1 is highboost filtering
amount = 1.5
if method == "Unsharp masking":
    amount = st.sidebar.slider("Amount (k)", min_value=0.5, max_value=5.0, value=1.5, step=0.5)

# Test noise: our sample photos have almost no noise, so we can add some to test the filters
st.sidebar.header("Test noise")
noise_type = st.sidebar.selectbox("Add noise", ["None", "Salt & pepper", "Gaussian"])

# Option to show the Fourier spectrum of the original and the result
st.sidebar.header("Frequency domain")
show_spectrum = st.sidebar.checkbox("Show Fourier spectrum", value=True)

# File uploader, only image files are accepted
uploaded = st.file_uploader("Upload a document photo", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    # The uploaded file comes as raw bytes, so we convert it to a numpy array first
    data = np.frombuffer(uploaded.read(), np.uint8)
    # Decode the bytes into a grayscale image: a 2D matrix f(x, y) with values 0-255
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)

    # Add test noise if selected
    if noise_type == "Salt & pepper":
        img = add_salt_pepper(img, amount=0.05)
    elif noise_type == "Gaussian":
        img = add_gaussian_noise(img, sigma=15)

    # Measure the image and find its problems
    stats = image_statistics(img)
    problems = (
        diagnose_pattern(stats)
        + diagnose_lighting(stats)
        + diagnose_brightness_contrast(stats)
        + diagnose_sharpness(stats)
    )

    # Diagnosis section
    st.subheader("Diagnosis")
    st.write(
        f"Mean: {stats['mean']:.1f}  |  Std: {stats['std']:.1f}  |  "
        f"Intensity range: {stats['p1']:.0f} - {stats['p99']:.0f} (width {stats['range']:.0f})  |  "
        f"Lighting unevenness: {stats['unevenness']:.0f}  |  Sharpness: {stats['sharpness']:.0f}  |  "
        f"Spectrum peaks: {stats['periodic_peaks']}"
    )
    if problems:
        for code in problems:
            if code == "unreadable_blur":
                st.error(PROBLEM_MESSAGES[code])    # red box: the photo should be retaken
            else:
                st.warning(PROBLEM_MESSAGES[code])  # yellow box: the problem can be fixed
    else:
        st.success("No problem detected.")

    # Apply the selected enhancement
    notch_mask = None  # the filter H(u, v) of the moire removal, shown in the spectrum section
    if method == "Automatic":
        result, steps = auto_enhance(img, problems)
        label = " + ".join(steps) if steps else "No change needed"
    elif method == "Gamma correction":
        result = gamma_correction(img, gamma)
        label = f"Gamma correction (γ = {gamma})"
    elif method == "Contrast stretching":
        result = contrast_stretch(img)
        label = "Contrast stretching"
    elif method == "Histogram equalization":
        result = histogram_equalization(img)
        label = "Histogram equalization"
    elif method == "Local equalization (CLAHE)":
        result = local_equalization(img)
        label = "Local equalization (CLAHE)"
    elif method == "Shading correction":
        result = shading_correction(img)
        label = "Shading correction (f / i)"
    elif method == "Unsharp masking":
        result = unsharp_masking(img, k=amount)
        label = f"Unsharp masking (k = {amount})"
    elif method == "Moire removal (notch filter)":
        result, notch_mask = remove_periodic_pattern(img)
        label = "Moire removal (notch filter in the frequency domain)"
    elif method == "Mean filter (box)":
        result = mean_filter(img, ksize)
        label = f"Mean filter ({ksize}x{ksize})"
    elif method == "Gaussian filter":
        result = gaussian_filter(img, ksize)
        label = f"Gaussian filter ({ksize}x{ksize})"
    elif method == "Median filter":
        result = median_filter(img, ksize)
        label = f"Median filter ({ksize}x{ksize})"
    elif method == "Negative":
        result = negative(img)
        label = "Negative"
    else:
        result = img
        label = "None"

    # Original on the left, result on the right
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original")
        st.image(img)
        show_histogram(img, "Original histogram")
        st.write(f"Mean: {img.mean():.1f}  |  Std: {img.std():.1f}")

    with col2:
        st.subheader("Result")
        st.caption(label)
        st.image(result)
        show_histogram(result, "Result histogram")
        st.write(f"Mean: {result.mean():.1f}  |  Std: {result.std():.1f}")

    # For shading correction, also show the estimated illumination i(x, y)
    if method == "Shading correction" or (method == "Automatic" and "uneven_lighting" in problems):
        st.subheader("Estimated illumination i(x, y)")
        st.image(estimate_illumination(img), width=400)

    # Fourier spectrum of the original and the result (Lecture 5-6)
    if show_spectrum:
        st.subheader("Fourier spectrum |F(u, v)| (log scale)")
        spec_col1, spec_col2 = st.columns(2)
        with spec_col1:
            st.image(spectrum_image(fourier_transform(img)), caption="Original")
        with spec_col2:
            st.image(spectrum_image(fourier_transform(result)), caption="Result")
        if notch_mask is not None:
            st.image(np.uint8(notch_mask * 255), width=400,
                     caption="Notch filter H(u, v): black = removed frequencies")
