
import os
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

MODEL_PATH = "mnist_cnn.keras"
IMAGE_DIR = "my_digits"

def preprocess(img_path):
    img = Image.open(img_path).convert("L")

    # If background is white, invert to MNIST style
    if np.array(img).mean() > 127:
        img = ImageOps.invert(img)

    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    arr = np.array(img).astype("float32") / 255.0
    arr = arr[None, ..., None]
    return arr

def main():
    model = tf.keras.models.load_model(MODEL_PATH)

    files = sorted([
        f for f in os.listdir(IMAGE_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    print("File\t\tPredicted\tConfidence")
    print("-" * 40)

    for f in files:
        x = preprocess(os.path.join(IMAGE_DIR, f))
        probs = model.predict(x, verbose=0)[0]
        pred = np.argmax(probs)
        conf = np.max(probs)
        print(f"{f}\t{pred}\t\t{conf:.3f}")

if __name__ == "__main__":
    main()
