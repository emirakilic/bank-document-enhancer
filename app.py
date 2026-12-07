import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.analysis import normalized_histogram

# Page title and short description of the project
st.title("Bank Document Enhancer")
st.write("Quality check and enhancement for mobile banking document photos")

# File uploader, only image files are accepted
uploaded = st.file_uploader("Upload a document photo", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    # The uploaded file comes as raw bytes, so we convert it to a numpy array first
    data = np.frombuffer(uploaded.read(), np.uint8)

    # Decode the bytes into an image and read it directly as grayscale.
    # The result is a 2D matrix f(x, y) where each value is an intensity between 0 and 255
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)

    # Normalized histogram of the image (256 probabilities, one per intensity level)
    p = normalized_histogram(img)

    # Split the page into two columns: image on the left, histogram on the right
    col1, col2 = st.columns(2)

    with col1:
        st.image(img, caption=f"Grayscale image, size: {img.shape[1]}x{img.shape[0]} pixels")

    with col2:
        # Bar chart of the normalized histogram: x axis is intensity (0-255), y axis is p(r_k)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(range(256), p, width=1.0, color="gray")
        ax.set_xlim(0, 255)
        ax.set_xlabel("Intensity level (r_k)")
        ax.set_ylabel("p(r_k)")
        ax.set_title("Normalized histogram")
        st.pyplot(fig)

    # Mean intensity: a high value means the image is bright, a low value means it is dark
    st.write(f"Mean intensity: {img.mean():.1f}")

    # Temporary check: the normalized histogram must always sum to 1 (Lecture 3)
    st.write(f"Sum of p(r_k): {p.sum():.4f}")