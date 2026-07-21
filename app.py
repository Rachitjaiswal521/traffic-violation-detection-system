"""
Traffic Violation Detection Web App
------------------------------------
Upload an image -> YOLOv8 model detects helmet / triple-riding / plate
violations -> annotated result + violation report shown in browser.

Run:
    pip install -r requirements.txt
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import uuid
from datetime import datetime

import cv2
from flask import Flask, render_template, request, redirect, url_for, flash
from ultralytics import YOLO
from werkzeug.utils import secure_filename

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
CONF_THRESHOLD = 0.35  # tweak this if you get too many/few detections

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB
app.secret_key = "dev-secret-key-change-me"

# Load the model once at startup (not per-request -> much faster)
print("Loading YOLOv8 model...")
model = YOLO(MODEL_PATH)
CLASS_NAMES = model.names  # {0: 'Plate', 1: 'WithHelmet', 2: 'WithoutHelmet', 3: 'TripleRiding'}
print("Model loaded. Classes:", CLASS_NAMES)

# Violation classes vs informational classes
VIOLATION_CLASSES = {"WithoutHelmet", "TripleRiding"}
BOX_COLORS = {
    "WithHelmet": (76, 175, 80),      # green
    "WithoutHelmet": (0, 0, 220),     # red
    "TripleRiding": (0, 140, 255),    # orange
    "Plate": (255, 200, 0),           # cyan-ish
}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def run_inference(image_path):
    """Run YOLOv8 on the image, draw boxes, return (result_image_path, detections, violations)."""
    results = model.predict(source=image_path, conf=CONF_THRESHOLD, verbose=False)
    result = results[0]

    img = cv2.imread(image_path)

    detections = []
    violations = []

    for box in result.boxes:
        cls_id = int(box.cls[0])
        cls_name = CLASS_NAMES[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        detections.append({
            "class": cls_name,
            "confidence": round(conf * 100, 1),
            "box": [x1, y1, x2, y2],
        })

        if cls_name in VIOLATION_CLASSES:
            violations.append({"class": cls_name, "confidence": round(conf * 100, 1)})

        color = BOX_COLORS.get(cls_name, (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {conf * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)

    result_filename = f"result_{uuid.uuid4().hex[:10]}.jpg"
    result_path = os.path.join(RESULT_FOLDER, result_filename)
    cv2.imwrite(result_path, img)

    return result_filename, detections, violations


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        flash("No file selected.")
        return redirect(url_for("index"))

    file = request.files["image"]

    if file.filename == "":
        flash("No file selected.")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Unsupported file type. Please upload a PNG/JPG/JPEG/WEBP image.")
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex[:10]}_{filename}"
    upload_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(upload_path)

    result_filename, detections, violations = run_inference(upload_path)

    is_violation = len(violations) > 0
    plate_detected = any(d["class"] == "Plate" for d in detections)

    return render_template(
        "result.html",
        original_image=url_for("static", filename=f"uploads/{unique_name}"),
        result_image=url_for("static", filename=f"results/{result_filename}"),
        detections=detections,
        violations=violations,
        is_violation=is_violation,
        plate_detected=plate_detected,
        timestamp=datetime.now().strftime("%d %b %Y, %I:%M %p"),
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
