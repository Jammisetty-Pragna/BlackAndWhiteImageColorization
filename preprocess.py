import os
import cv2
import numpy as np

IMAGE_SIZE = 256
DATASET_PATH = "data/tiny-imagenet-200/train"
OUTPUT_DIR = "data/preprocessed_batches"
BATCH_SIZE = 1000  # Process 1000 images at a time

def process_and_save_batches(folder, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    L_batch, AB_batch = [], []
    batch_index, total_count = 0, 0

    for class_folder in os.listdir(folder):
        class_path = os.path.join(folder, class_folder, "images")
        if not os.path.exists(class_path):
            continue

        for file in os.listdir(class_path):
            if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff")) or file.endswith(".JPEG"):
                img_path = os.path.join(class_path, file)
                img = cv2.imread(img_path)
                if img is None:
                    continue

                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (image_size, image_size))

                lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
                L, A, B = cv2.split(lab)

                L = L / 255.0
                A = (A - 128) / 128
                B = (B - 128) / 128

                L_batch.append(L)
                AB_batch.append(np.stack((A, B), axis=-1))
                total_count += 1

                # Save batch when full
                if len(L_batch) >= batch_size:
                    np.save(os.path.join(OUTPUT_DIR, f"L_batch_{batch_index}.npy"), np.array(L_batch))
                    np.save(os.path.join(OUTPUT_DIR, f"AB_batch_{batch_index}.npy"), np.array(AB_batch))
                    print(f"Saved batch {batch_index} with {len(L_batch)} images")
                    batch_index += 1
                    L_batch, AB_batch = [], []

    # Save remaining images
    if L_batch:
        np.save(os.path.join(OUTPUT_DIR, f"L_batch_{batch_index}.npy"), np.array(L_batch))
        np.save(os.path.join(OUTPUT_DIR, f"AB_batch_{batch_index}.npy"), np.array(AB_batch))
        print(f"Saved final batch {batch_index} with {len(L_batch)} images")

    print(f"Total images processed: {total_count}")

if __name__ == "__main__":
    process_and_save_batches(DATASET_PATH)
