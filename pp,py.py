pp.py
------
Flask web application for the Plant Disease Detection System.

- GET  /        -> upload form
- POST /predict -> run trained CNN on the uploaded image and show the result

Model and label paths are configurable via environment variables:
    MODEL_PATH   (default: plant_disease_model.h5)
    LABELS_PATH  (default: class_indices.json)
    IMG_SIZE     (default: 128)
"""

import os
import uuid

from flask import Flask, render_template, request, url_for
from severity.severity import calculate_severity
from utils import load_trained_model, load_class_labels, predict_disease

# ---- Configuration (no hardcoded dataset paths) ----
MODEL_PATH = os.environ.get("MODEL_PATH", "plant_disease_model.h5")
LABELS_PATH = os.environ.get("LABELS_PATH", "class_indices.json")
IMG_SIZE = int(os.environ.get("IMG_SIZE", "128"))
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp", "gif"}

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload cap

# ---- Lazy model loading ----
# We avoid loading the heavy Keras model until the first request,
# so the app can start even before training is complete.
_model = None
_labels = None


def get_model():
    global _model, _labels
    if _model is None:
        _model = load_trained_model(MODEL_PATH)
        _labels = load_class_labels(LABELS_PATH)
    return _model, _labels


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


@app.route("/", methods=["GET"])
def index():
    """Render the upload form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Handle the uploaded image and return the predicted disease."""
    if "image" not in request.files:
        return render_template("index.html", error="No file part in request.")

    file = request.files["image"]
    if file.filename == "":
        return render_template("index.html", error="No file selected.")

    if not allowed_file(file.filename):
        return render_template(
            "index.html",
            error="Unsupported file type. Use PNG, JPG, JPEG, BMP, or GIF.",
        )

    # Save the uploaded file with a unique name to avoid collisions.
    ext = file.filename.rsplit(".", 1)[1].lower()
    safe_name = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
    file.save(save_path)

    try:
        model, labels = get_model()

        label, confidence, all_scores = predict_disease(
            model,
            save_path,
            class_labels=labels,
            target_size=(IMG_SIZE, IMG_SIZE),
        )

        # ---- Severity Calculation ----
        severity, infected_percentage = calculate_severity(save_path)

    except FileNotFoundError as e:
        return render_template("index.html", error=str(e))

    except Exception as e:  # noqa: BLE001
        return render_template("index.html", error=f"Prediction failed: {e}")

    image_url = url_for("static_uploads", filename=safe_name)

    return render_template(
        "index.html",
        prediction=label,
        confidence=f"{confidence:.2f}",
        severity=severity,
        infected_percentage=infected_percentage,
        scores=all_scores,
        image_url=image_url,
    )


# Serve uploaded files so the result page can display the user's image.
from flask import send_from_directory


@app.route("/uploads/<path:filename>")
def static_uploads(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


if __name__ == "__main__":
    # Host 0.0.0.0 so it works inside containers; port configurable via PORT.
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)