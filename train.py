import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# Paths
DATA_DIR = "data/preprocessed_batches"
MODEL_SAVE_PATH = "colorization_model.h5"
CHECKPOINT_PATH = "checkpoints/color_model_checkpoint.h5"
EPOCH_FILE = "checkpoints/epoch.txt"
TOTAL_EPOCHS = 10

# Model Definition
def build_model():
    inputs = layers.Input(shape=(256, 256, 1))
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)
    outputs = layers.Conv2D(2, (3, 3), activation='tanh', padding='same')(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss=tf.keras.losses.MeanSquaredError())
    return model

# Batch generator
def batch_generator():
    L_files = sorted([f for f in os.listdir(DATA_DIR) if f.startswith("L_batch")])
    AB_files = sorted([f for f in os.listdir(DATA_DIR) if f.startswith("AB_batch")])
    for L_file, AB_file in zip(L_files, AB_files):
        L = np.load(os.path.join(DATA_DIR, L_file))
        AB = np.load(os.path.join(DATA_DIR, AB_file))
        yield L, AB

if __name__ == "__main__":
    print("Starting / Resuming training...")

    os.makedirs("checkpoints", exist_ok=True)

    # Load model if checkpoint exists
    if os.path.exists(CHECKPOINT_PATH):
        print("Loading model from checkpoint...")
        model = tf.keras.models.load_model(CHECKPOINT_PATH, compile=False)
        model.compile(optimizer='adam', loss=tf.keras.losses.MeanSquaredError())
    else:
        model = build_model()

    # Figure out starting epoch
    start_epoch = 0
    if os.path.exists(EPOCH_FILE):
        with open(EPOCH_FILE, "r") as f:
            start_epoch = int(f.read().strip())

    print(f"Resuming from epoch {start_epoch+1} of {TOTAL_EPOCHS}")

    # Setup checkpoint callback
    checkpoint_cb = callbacks.ModelCheckpoint(
        CHECKPOINT_PATH, save_best_only=False, save_weights_only=False
    )

    # Train
    for epoch in range(start_epoch, TOTAL_EPOCHS):
        print(f"\nEpoch {epoch+1}/{TOTAL_EPOCHS}")
        for L, AB in batch_generator():
            model.fit(L, AB, batch_size=16, epochs=1, verbose=1, callbacks=[checkpoint_cb])

        # Save epoch progress
        with open(EPOCH_FILE, "w") as f:
            f.write(str(epoch+1))

    # Final save
    model.save(MODEL_SAVE_PATH)
    print(f"Final model saved as {MODEL_SAVE_PATH}")
