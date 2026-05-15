"""
train.py
--------
Training script for the Plant Disease Detection CNN.

Expected dataset structure:

dataset/
    train/
        ClassA/
        ClassB/
        ...
    valid/
        ClassA/
        ClassB/
        ...

No validation_split is used because dataset is already split.
"""

import argparse
import json
import os

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import build_cnn


def parse_args():
    parser = argparse.ArgumentParser(description="Train Plant Disease CNN")

    parser.add_argument(
        "--dataset",
        type=str,
        default=os.environ.get("DATASET_DIR", "./dataset"),
        help="Path to dataset folder containing train/ and valid/",
    )

    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)   # 🔥 reduced for laptop
    parser.add_argument("--epochs", type=int, default=10)       # 🔥 reduced for safety

    parser.add_argument(
        "--model-out",
        type=str,
        default="plant_disease_model.h5",
    )

    parser.add_argument(
        "--labels-out",
        type=str,
        default="class_indices.json",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if os.path.exists(args.model_out):
        print(f"Model already exists at {args.model_out}. Skipping training.")
        return
    # ---- Paths ----
    train_path = os.path.join(args.dataset, "train")
    valid_path = os.path.join(args.dataset, "valid")

    if not os.path.isdir(train_path) or not os.path.isdir(valid_path):
        raise FileNotFoundError(
            f"Expected folders:\n{train_path}\n{valid_path}\nCheck your dataset structure."
        )

    img_size = (args.img_size, args.img_size)

    # ---- Data Generators ----
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
    )

    valid_datagen = ImageDataGenerator(rescale=1.0 / 255)

    # ---- Load Data ----
    train_generator = train_datagen.flow_from_directory(
        train_path,
        target_size=img_size,
        batch_size=args.batch_size,
        class_mode="categorical",
        shuffle=True,
    )

    val_generator = valid_datagen.flow_from_directory(
        valid_path,
        target_size=img_size,
        batch_size=args.batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    num_classes = train_generator.num_classes
    print(f"\nFound {num_classes} classes")
    print(train_generator.class_indices)

    # ---- Build Model ----
    model = build_cnn(
        input_shape=(args.img_size, args.img_size, 3),
        num_classes=num_classes,
    )

    model.summary()

    # ---- Train ----
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=args.epochs,
    )

    # ---- Save Model ----
    model.save(args.model_out)
    print(f"\nModel saved to: {args.model_out}")

    # ---- Save Labels ----
    idx_to_class = {v: k for k, v in train_generator.class_indices.items()}
    with open(args.labels_out, "w") as f:
        json.dump(idx_to_class, f, indent=2)

    print(f"Labels saved to: {args.labels_out}")

    # ---- Final Metrics ----
    print("\nTraining complete.")
    print(f"Final train acc: {history.history['accuracy'][-1]}")
    print(f"Final val acc:   {history.history['val_accuracy'][-1]}")


if __name__ == "__main__":
    main()