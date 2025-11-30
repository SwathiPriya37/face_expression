# Facial Expression Recognition — YOLO training pipeline

This project contains scripts to prepare a 7-class facial expression dataset for YOLO training, train a YOLOv8 model (Ultralytics), evaluate it, and run inference.

Classes (expected folder names under `face_expression`):
- `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`

Files:
- `prepare_dataset.py`: Detect faces in class folders and produce `dataset/` in YOLO format.
- `utils/face_detector.py`: MTCNN wrapper utilities.
- `data.yaml`: YOLO dataset config (points to `dataset/`).
- `train_yolo.py`: Train using `ultralytics` API.
- `evaluate.py`: Evaluate trained weights on the validation split and print metrics.
- `infer.py`: Run inference on images or webcam.
- `crop_faces.py`: Crop faces from YOLO-labeled images for classifier training.
- `local_classifier.py`: Train and run a small ResNet-based classifier on crops.
- `gemini_wrapper.py`: Template for Vertex AI / Gemini integration.
- `app.py`: Flask demo app with simple frontend.
- `templates/index.html` and `static/style.css`: UI files.
- `requirements.txt`: Python dependencies.

Quick start (PowerShell):

Install dependencies (recommended in a virtual env):
```powershell
python -m pip install -r requirements.txt
```

Prepare the dataset (adjust paths if needed):
```powershell
python prepare_dataset.py --src_dir face_expression --out_dir dataset --val_split 0.2
```

Train YOLOv8 (uses pretrained `yolov8n.pt` by default):
```powershell
python train_yolo.py --data data.yaml --epochs 50 --imgsz 640 --batch 16 --name expr_yolo
```

Evaluate (replace weights path if different):
```powershell
python evaluate.py --weights runs/train/expr_yolo/weights/best.pt --data data.yaml
```

Inference (image):
```powershell
python infer.py --weights runs/train/expr_yolo/weights/best.pt --source path\to\image.jpg
```

Inference (webcam):
```powershell
python infer.py --weights runs/train/expr_yolo/weights/best.pt --source 0
```

Demo app and Gemini integration
---------------------------------
- A simple demo app is provided in two variants: the original `app.py` (Flask) and `app_fastapi.py` (FastAPI). Both use the same frontend located in `templates/index.html` and styles in `static/style.css`.

- FastAPI (recommended): run the FastAPI server with `uvicorn`:

```powershell
& "C:\Users\Swathi priya\OneDrive\Documents\Face_Recognition\.venv\Scripts\python.exe" -m uvicorn app_fastapi:app --reload --port 8000
# open http://127.0.0.1:8000 in your browser
```

- Flask (existing):

```powershell
& "C:\Users\Swathi priya\OneDrive\Documents\Face_Recognition\.venv\Scripts\python.exe" app.py
# open http://127.0.0.1:5000 in your browser
```

- Gemini (Gemini-2.5-flash) integration is optional. To enable:
  - Deploy the Gemini model to Vertex AI and get an `endpoint_id`.
  - Set `GOOGLE_APPLICATION_CREDENTIALS` to the path of a service account JSON file with Vertex AI permissions.
  - Optionally set `GOOGLE_CLOUD_PROJECT` environment variable.
  - `gemini_wrapper.py` contains a template `classify_image_with_gemini` showing how to call your Vertex AI endpoint. Edit it to match your deployed model input/output format.

- If you don't have a Gemini endpoint, the demo will try to use a local classifier `classifier.pt` (trainable using `local_classifier.py` after cropping faces with `crop_faces.py`).
