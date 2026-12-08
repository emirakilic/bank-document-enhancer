import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.analysis import normalized_histogram
from src.enhancement import negative, gamma_correction, contrast_stretch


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
    "Method", ["None", "Gamma correction", "Contrast stretching", "Negative"]
)
gamma = 1.0
if method == "Gamma correction":
    gamma = st.sidebar.slider("Gamma (γ)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)

# File uploader, only image files are accepted
uploaded = st.file_uploader("Upload a document photo", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    # The uploaded file comes as raw bytes, so we convert it to a numpy array first
    data = np.frombuffer(uploaded.read(), np.uint8)
    # Decode the bytes into a grayscale image: a 2D matrix f(x, y) with values 0-255
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)

    # Apply the selected enhancement
    if method == "Gamma correction":
        result = gamma_correction(img, gamma)
    elif method == "Contrast stretching":
        result = contrast_stretch(img)
    elif method == "Negative":
        result = negative(img)
    else:
        result = img

    # Original on the left, result on the right
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original")
        st.image(img)
        show_histogram(img, "Original histogram")
        st.write(f"Mean: {img.mean():.1f}  |  Std: {img.std():.1f}")

    with col2:
        st.subheader(f"Result: {method}")
        st.image(result)
        show_histogram(result, "Result histogram")
        st.write(f"Mean: {result.mean():.1f}  |  Std: {result.std():.1f}")