import os
import uuid
import sqlite3
from datetime import datetime

from flask import Flask, render_template, request, url_for, send_from_directory, send_file

from utils import load_trained_model, load_class_labels, predict_disease
from severity.severity import calculate_severity
from utils import DISEASE_INFO

from reportlab.pdfgen import canvas

# ---------------- CONFIG ----------------
MODEL_PATH = "plant_disease_model.h5"
LABELS_PATH = "class_indices.json"
IMG_SIZE = 128

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "static/uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR


# ---------------- DATABASE INIT ----------------
def init_db():
    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image TEXT,
            disease TEXT,
            confidence REAL,
            severity TEXT,
            infected REAL,
            time TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()


# ---------------- LOAD MODEL ----------------
_model = None
_labels = None

def get_model():
    global _model, _labels
    if _model is None:
        _model = load_trained_model(MODEL_PATH)
        _labels = load_class_labels(LABELS_PATH)
    return _model, _labels


# ---------------- HOME ----------------
@app.route("/")
def index():
    return render_template("index.html")


# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    ext = file.filename.split(".")[-1]
    filename = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    model, labels = get_model()

    label, confidence, _ = predict_disease(
        model,
        save_path,
        class_labels=labels,
        target_size=(IMG_SIZE, IMG_SIZE)
    )

    severity, infected = calculate_severity(save_path)

    # ---------------- DISEASE INFO ----------------
    info = DISEASE_INFO.get(label, {
        "cause": "Unknown",
        "symptoms": "Not available",
        "cure": "Consult agricultural expert"
    })

    # ---------------- SAVE HISTORY ----------------
    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.execute("""
        INSERT INTO history (image, disease, confidence, severity, infected, time)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        filename,
        label,
        float(confidence),
        severity,
        infected,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))
    conn.commit()
    conn.close()

    return render_template(
        "index.html",
        prediction=label,
        confidence=round(confidence, 2),
        severity=severity,
        infected=infected,
        image_url=url_for("uploaded_file", filename=filename),

        # disease info
        cause=info["cause"],
        symptoms=info["symptoms"],
        cure=info["cure"]
    )


# ---------------- HISTORY PAGE ----------------
@app.route("/history")
def history():
    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.execute("SELECT * FROM history ORDER BY id DESC")
    data = c.fetchall()
    conn.close()

    return render_template("history.html", data=data)


# ---------------- PDF DOWNLOAD ----------------
@app.route("/download_pdf/<int:id>")
def download_pdf(id):

    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.execute("SELECT * FROM history WHERE id=?", (id,))
    row = c.fetchone()
    conn.close()

    if not row:
        return "Record not found"

    pdf_name = f"report_{id}.pdf"
    c = canvas.Canvas(pdf_name)

    c.drawString(100, 800, "Plant Disease Detection Report")
    c.drawString(100, 770, f"Disease: {row[2]}")
    c.drawString(100, 750, f"Confidence: {row[3]}%")
    c.drawString(100, 730, f"Severity: {row[4]}")
    c.drawString(100, 710, f"Infected Area: {row[5]}%")
    c.drawString(100, 690, f"Time: {row[6]}")

    c.save()

    return send_file(pdf_name, as_attachment=True)


# ---------------- SERVE UPLOADED FILES ----------------
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)