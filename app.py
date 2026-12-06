import streamlit as st
import cv2
import numpy as np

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

    st.image(img, caption=f"Grayscale image, size: {img.shape[1]}x{img.shape[0]} pixels")

    # Mean intensity of the image (average of all pixel values).
    # A high value means the image is bright, a low value means it is dark
    st.write(f"Mean intensity: {img.mean():.1f}")