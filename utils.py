"""
utils.py
--------
Helper functions used by the Flask app to load the trained model,
preprocess uploaded images, and produce a human-readable prediction.
"""

import json
import os

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


def load_trained_model(model_path: str):
    """Load a Keras .h5 model from disk."""
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Train one first using train.py."
        )
    return load_model(model_path)


def load_class_labels(labels_path: str):
    """
    Load the class index -> class name mapping written by train.py.
    Falls back to a generic mapping if the file is missing.
    """
    if not os.path.isfile(labels_path):
        return None
    with open(labels_path, "r") as f:
        raw = json.load(f)
    # JSON keys are strings; convert back to int for indexing.
    return {int(k): v for k, v in raw.items()}


def preprocess_image(file_path: str, target_size=(128, 128)):
    """
    Load an image from disk and convert it to a normalized
    batch tensor shaped (1, H, W, 3) ready for model.predict.
    """
    img = image.load_img(file_path, target_size=target_size)
    arr = image.img_to_array(img)        # shape (H, W, 3)
    arr = arr / 255.0                    # match training rescale
    arr = np.expand_dims(arr, axis=0)    # add batch dim
    return arr


def predict_disease(model, file_path: str, class_labels=None,
                    target_size=(128, 128)):
    """
    Run inference on a single image and return:
        (predicted_label, confidence_percent, all_class_scores)
    """
    x = preprocess_image(file_path, target_size=target_size)
    preds = model.predict(x)[0]                 # 1D array of class probabilities
    top_idx = int(np.argmax(preds))
    confidence = float(preds[top_idx]) * 100.0

    if class_labels and top_idx in class_labels:
        label = class_labels[top_idx]
    else:
        label = f"Class {top_idx}"

    # Build a sorted list of (label, score%) for display.
    all_scores = []
    for i, p in enumerate(preds):
        name = class_labels[i] if class_labels and i in class_labels else f"Class {i}"
        all_scores.append((name, float(p) * 100.0))
    all_scores.sort(key=lambda t: t[1], reverse=True)

    return label, confidence, all_scores
DISEASE_INFO = {

    # 🍎 APPLE
    "Apple___Apple_scab": {
        "cause": "Fungal infection (Venturia inaequalis)",
        "symptoms": "Dark olive-green spots on leaves, premature leaf drop",
        "cure": "Use fungicides like mancozeb or captan. Remove infected leaves."
    },

    "Apple___Black_rot": {
        "cause": "Fungal disease (Botryosphaeria obtusa)",
        "symptoms": "Dark lesions on leaves and fruit rot",
        "cure": "Prune infected branches and apply copper-based fungicide."
    },

    # 🍅 TOMATO
    "Tomato___Early_blight": {
        "cause": "Fungus (Alternaria solani)",
        "symptoms": "Brown concentric rings on leaves",
        "cure": "Use copper sprays and practice crop rotation."
    },

    "Tomato___Late_blight": {
        "cause": "Oomycete (Phytophthora infestans)",
        "symptoms": "Water-soaked lesions, leaf decay",
        "cure": "Apply fungicides and avoid overwatering."
    },

    # 🌽 CORN / MAIZE
    "Corn_(maize)___Common_rust": {
        "cause": "Fungal infection (Puccinia sorghi)",
        "symptoms": "Small reddish-brown pustules on leaves",
        "cure": "Use resistant varieties and fungicide sprays."
    },

    # 🍇 GRAPE
    "Grape___Black_rot": {
        "cause": "Fungal infection (Guignardia bidwellii)",
        "symptoms": "Black circular lesions on leaves and fruits",
        "cure": "Remove infected parts and apply fungicides."
    },

    # 🥔 POTATO
    "Potato___Late_blight": {
        "cause": "Oomycete infection",
        "symptoms": "Dark patches, leaf decay, rotting tubers",
        "cure": "Spray fungicides and ensure good drainage."
    },

    # 🌱 HEALTHY
    "Healthy": {
        "cause": "No disease detected",
        "symptoms": "No visible symptoms",
        "cure": "No treatment required"
    }
}