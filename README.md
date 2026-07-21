# Traffic Violation Scanner (Bike Model)

A local Flask web app for your traffic violation project. Upload a photo,
the trained YOLOv8 model (`WithHelmet`, `WithoutHelmet`, `TripleRiding`, `Plate`)
runs inference, and the page shows an annotated image + a violation report,
with a button to scan another image.

## 1. Setup

```bash
cd violation_app
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Run

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

## 3. How it works

- `app.py` loads `models/best.pt` once at startup (fast — no reload per request).
- `POST /upload` receives the image, runs `model.predict()`, draws colored
  boxes (red = no helmet, orange = triple riding, green = has helmet,
  yellow = plate), and saves the annotated image to `static/results/`.
- The result page separates **violations** (`WithoutHelmet`, `TripleRiding`)
  from informational detections (`WithHelmet`, `Plate`) and tells you whether
  a plate was found — this is the exact hook point for your teammates'
  challan-generation step (`plate_detected` flag in `app.py`).
- "Scan Another Image" just goes back to `/`, no server restart needed.

## 4. Wiring in your car model / vehicle-type classifier

Since your pipeline routes bike vs. car through a separate YOLOv8-cls
classifier, the cleanest integration point is `run_inference()` in `app.py`:

```python
def run_inference(image_path):
    vehicle_type = classify_vehicle(image_path)   # your cls model
    if vehicle_type == "car":
        model = car_model
    else:
        model = bike_model
    ...
```

Load both `bike_model` and `car_model` (and the classifier) once at the top
of `app.py`, next to the existing `model = YOLO(MODEL_PATH)` line, so you're
not reloading weights on every upload.

## 5. Tuning

- `CONF_THRESHOLD` in `app.py` (default `0.35`) — lower it if real violations
  are being missed, raise it if you're getting false positives.
- `VIOLATION_CLASSES` — controls which class names count as a "violation" vs
  just an informational detection.

## 6. Deploying beyond localhost

This uses Flask's built-in dev server, which is fine for a demo/viva. For
anything public-facing, run behind `gunicorn`/`waitress` and put it on a real
host (Render, Railway, a college server, etc.) — ping me if you want that
walked through.
