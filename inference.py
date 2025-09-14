import os
import argparse
import numpy as np
import cv2
import tensorflow as tf

# Paths
MODEL_PATH = "colorization_model.h5"

# Load model
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# Preprocess image
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)   # convert to LAB
    img = cv2.resize(img, (256, 256))            # resize
    L = img[:, :, 0]                             # take L channel
    L = L.astype("float32") / 255.0
    L = L.reshape(1, 256, 256, 1)                # model expects 4D
    return L, img.shape[:2]                      # return original size too

# Postprocess and save
def postprocess_and_save(L, AB, output_path, original_shape):
    AB = AB[0]                                   # remove batch dim
    AB = cv2.resize(AB, (original_shape[1], original_shape[0]))
    L = (L[0, :, :, 0] * 255).astype("uint8")
    LAB = np.zeros((original_shape[0], original_shape[1], 3), dtype="uint8")
    LAB[:, :, 0] = L
    LAB[:, :, 1:] = (AB * 128).astype("uint8")   # scale back from tanh
    result = cv2.cvtColor(LAB, cv2.COLOR_LAB2BGR)
    cv2.imwrite(output_path, result)
    print(f"Colorized image saved as {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Image Colorization Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input grayscale image")
    parser.add_argument("--output", type=str, default="output.jpg", help="Path to save colorized image")
    args = parser.parse_args()

    # Run inference
    L, original_shape = preprocess_image(args.image)
    AB = model.predict(L)
    postprocess_and_save(L, AB, args.output, original_shape)
