"""
main.py

CLI to run YOLO face detection and classify detected faces using Gemini (if configured)
or a local classifier (`classifier.pt`). Produces an annotated output image and prints
JSON results to stdout.

Example:
  python main.py --image test.jpg --yolo_weights runs/train/expr_yolo/weights/best.pt --classifier classifier.pt
  python main.py --image test.jpg --use_gemini --endpoint_id YOUR_ENDPOINT_ID
"""
import argparse
from pathlib import Path
import json
import cv2
import numpy as np
from ultralytics import YOLO
from gemini_wrapper import is_configured, classify_image_with_gemini
from local_classifier import infer as local_infer


def annotate_and_save(img, faces, out_path: Path):
    for f in faces:
        x1,y1,x2,y2 = f['box']
        label = f.get('label', '')
        score = f.get('score', 0.0)
        cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(img, f"{label} {score:.2f}", (x1, max(10,y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    cv2.imwrite(str(out_path), img)


def run_detection_and_classify(image_path: Path, yolo_weights: str = 'yolov8n.pt', classifier_path: str = None, use_gemini: bool = False, endpoint_id: str = None):
    model = YOLO(yolo_weights)
    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f'Could not read image: {image_path}')
    res = model.predict(str(image_path), conf=0.25, imgsz=640)
    r = res[0]
    faces = []
    if len(r.boxes):
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        for b, cf in zip(boxes, confs):
            x1,y1,x2,y2 = map(int, b)
            h,w = img.shape[:2]
            x1 = max(0,min(w-1,x1)); x2 = max(0,min(w,x2))
            y1 = max(0,min(h-1,y1)); y2 = max(0,min(h,y2))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = img[y1:y2, x1:x2]
            crop_path = Path(f"crop_{x1}_{y1}_{x2}_{y2}.jpg")
            cv2.imwrite(str(crop_path), crop)
            label = None; score = 0.0
            if use_gemini and is_configured():
                # call gemini wrapper; requires endpoint_id and GCP setup
                label, score = classify_image_with_gemini(str(crop_path), endpoint_id=endpoint_id)
            elif classifier_path and Path(classifier_path).exists():
                label, score = local_infer(classifier_path, str(crop_path))
            else:
                label = 'no_model'
            faces.append({'box':[x1,y1,x2,y2], 'label': label, 'score': float(score)})
    else:
        # no faces detected
        pass
    out_img = image_path.parent / (image_path.stem + '_annotated.jpg')
    annotate_and_save(img, faces, out_img)
    result = {'input_image': str(image_path), 'output_image': str(out_img), 'faces': faces}
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--yolo_weights', type=str, default='yolov8n.pt')
    parser.add_argument('--classifier', type=str, default=None)
    parser.add_argument('--use_gemini', action='store_true')
    parser.add_argument('--endpoint_id', type=str, default=None)
    args = parser.parse_args()
    run_detection_and_classify(Path(args.image), args.yolo_weights, args.classifier, args.use_gemini, args.endpoint_id)


if __name__ == '__main__':
    main()
