"""
evaluate.py

Evaluate a trained YOLO model on the validation split and print classification metrics.

Usage:
    python evaluate.py --weights runs/train/expr_yolo/weights/best.pt --data data.yaml

This script treats each image as containing a single face and maps the highest-confidence
prediction to the image label.
"""
from ultralytics import YOLO
from pathlib import Path
import argparse
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import glob

CLASS_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']


def read_gt_label(label_path: Path):
    # read first class index from label file
    if not label_path.exists():
        return None
    with open(label_path, 'r') as f:
        line = f.readline().strip()
        if not line:
            return None
        parts = line.split()
        return int(parts[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--data', type=str, default='data.yaml')
    args = parser.parse_args()

    model = YOLO(args.weights)
    # parse data.yaml to find val images
    import yaml
    with open(args.data) as f:
        d = yaml.safe_load(f)
    val_dir = Path(d['val'])
    label_dir = Path('dataset/labels/val')
    imgs = sorted([p for p in val_dir.glob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png')])
    y_true = []
    y_pred = []
    for img_path in imgs:
        ytrue = read_gt_label(label_dir / (img_path.stem + '.txt'))
        if ytrue is None:
            continue
        res = model.predict(img_path, conf=0.25, imgsz=640)
        # res is a list (per batch). take first
        boxes = res[0].boxes
        if len(boxes) == 0:
            # no detection -> predict background; fallback to true (optional)
            yhat = -1
        else:
            # pick highest confidence box
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)
            idx = int(np.argmax(confs))
            yhat = int(classes[idx])
        y_true.append(ytrue)
        y_pred.append(yhat)

    # remove any -1 preds from metrics or treat as wrong
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    print('Confusion matrix:')
    print(cm)


if __name__ == '__main__':
    main()
