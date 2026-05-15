"""
model.py
--------
Defines the CNN architecture for plant disease classification.
The model uses Conv2D + ReLU + MaxPooling blocks, followed by
Flatten and Dense layers, ending with a Softmax output.
"""

from tensorflow.keras import layers, models


def build_cnn(input_shape=(128, 128, 3), num_classes=3):
    """
    Build and compile a CNN for image classification.

    Parameters
    ----------
    input_shape : tuple
        Shape of the input images (H, W, C). Default 128x128 RGB.
    num_classes : int
        Number of output disease classes (matches dataset folders).

    Returns
    -------
    keras.Model
        A compiled Keras Sequential CNN model.
    """

    # Sequential CNN: stack convolutional feature extractors,
    # then fully-connected classifier head.
    model = models.Sequential(name="PlantDiseaseCNN")

    # ---- Convolutional Block 1 ----
    # Detects low-level features (edges, color blobs).
    model.add(layers.Conv2D(32, (3, 3), activation="relu",
                            input_shape=input_shape, padding="same"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    # ---- Convolutional Block 2 ----
    # Detects mid-level features (textures, leaf veins, spots).
    model.add(layers.Conv2D(64, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    # ---- Convolutional Block 3 ----
    # Detects high-level features (disease patterns, shapes).
    model.add(layers.Conv2D(128, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    # ---- Convolutional Block 4 ----
    # Deeper representation for better separation of classes.
    model.add(layers.Conv2D(128, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    # ---- Classifier Head ----
    # Flatten 2D feature maps into a 1D vector.
    model.add(layers.Flatten())
    # Dropout to reduce overfitting on small datasets.
    model.add(layers.Dropout(0.5))
    # Dense hidden layer for non-linear combinations of features.
    model.add(layers.Dense(256, activation="relu"))
    # Softmax output: produces a probability per disease class.
    model.add(layers.Dense(num_classes, activation="softmax"))

    # Compile with Adam optimizer and categorical crossentropy
    # (suitable for multi-class one-hot labels from ImageDataGenerator).
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model