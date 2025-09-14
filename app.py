import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model

# Load trained model
MODEL_PATH = "colorization_model.h5"
model = load_model(MODEL_PATH, compile=False)
model.compile(optimizer="adam", loss=tf.keras.losses.MeanSquaredError())

# Preprocess uploaded image
def preprocess_image(image):
    img = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L = img[:, :, 0]
    L = L / 255.0
    L_resized = cv2.resize(L, (256, 256))
    L_resized = L_resized.reshape(1, 256, 256, 1)
    return L_resized, img.shape

# Postprocess predicted output
def postprocess_output(L, ab, original_shape):
    ab = ab[0]
    ab = cv2.resize(ab, (original_shape[1], original_shape[0]))
    L = L[0, :, :, 0] * 255
    L = cv2.resize(L, (original_shape[1], original_shape[0]))
    lab_output = np.zeros((original_shape[0], original_shape[1], 3), dtype=np.float32)
    lab_output[:, :, 0] = L
    lab_output[:, :, 1:] = ab * 128
    bgr_output = cv2.cvtColor(lab_output.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return bgr_output

# Streamlit UI
st.title("🖼️ Image Colorization App")
st.write("Upload a black & white image and get a colorized version")

uploaded_file = st.file_uploader("Choose a grayscale image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    st.image(img, caption="Uploaded Image", channels="BGR")

    # Preprocess + Predict
    L_resized, original_shape = preprocess_image(img)
    ab_pred = model.predict(L_resized)
    output_img = postprocess_output(L_resized, ab_pred, original_shape)

    # Show result
    st.image(output_img, caption="Colorized Image", channels="BGR")
