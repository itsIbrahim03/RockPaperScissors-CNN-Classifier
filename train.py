"""
Train Convolutional Neural Network on Rock-Paper-Scissors Dataset
"""
import sys, os
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import tensorflow as tf
from src.model import build_cnn_model

DATA_DIR = os.path.join(current_dir, "data")
IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32
EPOCHS = 15

def train():
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"Data directory not found at {DATA_DIR}")

    print("[*] Loading Rock-Paper-Scissors Dataset...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR, validation_split=0.2, subset="training", seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR, validation_split=0.2, subset="validation", seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE
    )

    class_names = train_ds.class_names
    print(f"[+] Classes ({len(class_names)}): {class_names}")

    # Pixel normalization [0, 1]
    norm = tf.keras.layers.Rescaling(1./255)
    train_ds = train_ds.map(lambda x, y: (norm(x), y)).cache().shuffle(1000).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(lambda x, y: (norm(x), y)).cache().prefetch(tf.data.AUTOTUNE)

    model = build_cnn_model(IMG_HEIGHT, IMG_WIDTH, len(class_names))
    model.summary()

    print(f"\n[*] Training for {EPOCHS} epochs...")
    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

    val_acc = history.history['val_accuracy'][-1]
    print(f"\n[+] Training Complete! Final Validation Accuracy: {val_acc * 100:.2f}%")

if __name__ == '__main__':
    train()
