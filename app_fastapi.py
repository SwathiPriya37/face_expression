"""
app_fastapi.py

FastAPI version of the demo app. Serves the same frontend in `templates/` and
provides an `/upload` endpoint that runs YOLO detection and then calls Gemini
or the local classifier for each detected face.

Run:
  uvicorn app_fastapi:app --reload

Note: this file expects the same helper files as earlier: `gemini_wrapper.py`
and `local_classifier.py` in the workspace.
"""
import uuid
from pathlib import Path
import os
import shutil
import cv2
from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from ultralytics import YOLO
from gemini_wrapper import is_configured, classify_image_with_gemini
from local_classifier import infer as local_infer

BASE = Path(__file__).parent
UPLOAD_DIR = BASE / 'uploads'
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI()
app.mount('/static', StaticFiles(directory=str(BASE / 'static')), name='static')
templates = Jinja2Templates(directory=str(BASE / 'templates'))

# lazy-loaded model
_yolo_model = None


def get_yolo_model(weights: str = 'yolov8n.pt'):
    global _yolo_model
    if _yolo_model is None:
        _yolo_model = YOLO(weights)
    return _yolo_model


@app.get('/', response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse('index.html', {'request': request})


@app.post('/upload', response_class=HTMLResponse)
async def upload(request: Request, image: UploadFile = File(...), use_gemini: str = Form(None)):
    # save upload
    suffix = Path(image.filename).suffix or '.jpg'
    fname = f"{uuid.uuid4().hex}{suffix}"
    path = UPLOAD_DIR / fname
    with path.open('wb') as f:
        shutil.copyfileobj(image.file, f)

    model = get_yolo_model()
    results = model.predict(str(path), conf=0.25, imgsz=640)
    r = results[0]
    faces = []
    if len(r.boxes):
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy() if len(r.boxes) else []
        img = cv2.imread(str(path))
        for b, cf in zip(boxes, confs):
            x1, y1, x2, y2 = map(int, b)
            # ensure valid crop
            h, w = img.shape[:2]
            x1 = max(0, min(w-1, x1)); x2 = max(0, min(w, x2))
            y1 = max(0, min(h-1, y1)); y2 = max(0, min(h, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = img[y1:y2, x1:x2]
            crop_name = f"crop_{uuid.uuid4().hex}.jpg"
            crop_path = UPLOAD_DIR / crop_name
            cv2.imwrite(str(crop_path), crop)
            label = None; score = 0.0
            if use_gemini == 'on' and is_configured():
                try:
                    label, score = classify_image_with_gemini(str(crop_path))
                except Exception as e:
                    label = f'gemini_error: {e}'
            else:
                try:
                    if Path('classifier.pt').exists():
                        label, score = local_infer('classifier.pt', str(crop_path))
                    else:
                        label = 'no_local_model'
                except Exception as e:
                    label = f'local_error: {e}'
            faces.append({'box':[int(x1),int(y1),int(x2),int(y2)], 'label': label, 'score': score, 'crop': crop_name})

    return templates.TemplateResponse('index.html', {'request': request, 'image': path.name, 'faces': faces})


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('app_fastapi:app', host='127.0.0.1', port=8000, reload=True)
