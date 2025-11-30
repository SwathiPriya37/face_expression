"""
Flask demo app for uploading images and getting emotion predictions.

It uses YOLOv8 for face detection and then either Gemini (if configured) or the
local classifier (if a model is provided) to predict emotion per detected face.

Usage:
  python app.py

Visit http://127.0.0.1:5000 to use the simple HTML frontend.
"""
from flask import Flask, request, render_template, send_from_directory
from pathlib import Path
from ultralytics import YOLO
import uuid
import os
import cv2
from gemini_wrapper import is_configured, classify_image_with_gemini
from local_classifier import infer as local_infer

UPLOAD_DIR = Path('uploads')
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
model = None
detector = None


def ensure_models(yolo_weights='yolov8n.pt'):
    global model, detector
    if model is None:
        model = YOLO(yolo_weights)
    if detector is None:
        detector = model


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    ensure_models()
    file = request.files.get('image')
    use_gemini = request.form.get('use_gemini') == 'on'
    if not file:
        return 'No file', 400
    fname = f"{uuid.uuid4().hex}.jpg"
    path = UPLOAD_DIR / fname
    file.save(path)

    results = model.predict(str(path), conf=0.25, imgsz=640)
    r = results[0]
    faces = []
    if len(r.boxes):
        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy() if len(r.boxes) else []
        confs = r.boxes.conf.cpu().numpy() if len(r.boxes) else []
        img = cv2.imread(str(path))
        for b, cf in zip(boxes, confs):
            x1, y1, x2, y2 = map(int, b)
            crop = img[y1:y2, x1:x2]
            crop_path = UPLOAD_DIR / f"crop_{uuid.uuid4().hex}.jpg"
            cv2.imwrite(str(crop_path), crop)
            label = None; score = 0.0
            if use_gemini and is_configured():
                try:
                    label, score = classify_image_with_gemini(str(crop_path))
                except Exception as e:
                    label = f'gemini_error: {e}'
            else:
                # fallback to local classifier if model exists
                try:
                    # expects a trained classifier file 'classifier.pt' in cwd
                    if Path('classifier.pt').exists():
                        label, score = local_infer('classifier.pt', str(crop_path))
                    else:
                        label = 'no_local_model'
                except Exception as e:
                    label = f'local_error: {e}'
            faces.append({'box':[x1,y1,x2,y2], 'label': label, 'score': score, 'crop': crop_path.name})
    else:
        faces = []

    return render_template('index.html', image=str(path.name), faces=faces)


@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(str(UPLOAD_DIR), filename)


if __name__ == '__main__':
    app.run(debug=True)
