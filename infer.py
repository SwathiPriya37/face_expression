"""
infer.py

Run inference with the trained YOLO model on images or webcam.

Usage examples:
    python infer.py --weights runs/train/expr_yolo/weights/best.pt --source path/to/image.jpg
    python infer.py --weights runs/train/expr_yolo/weights/best.pt --source 0  # webcam
"""
import argparse
from ultralytics import YOLO
import cv2
from pathlib import Path

CLASS_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']


def draw_predictions(img, boxes, classes, confs):
    for b, c, cf in zip(boxes, classes, confs):
        x1, y1, x2, y2 = map(int, b)
        label = f"{CLASS_NAMES[int(c)]} {cf:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--source', type=str, required=True, help='path to image/video or webcam index')
    parser.add_argument('--conf', type=float, default=0.25)
    args = parser.parse_args()

    model = YOLO(args.weights)
    src = args.source
    # detect if webcam int
    try:
        cam_idx = int(src)
        cap = cv2.VideoCapture(cam_idx)
        is_cam = True
    except Exception:
        cap = None
        is_cam = False

    if is_cam:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            results = model.predict(frame, conf=args.conf, imgsz=640)
            r = results[0]
            boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else []
            classes = r.boxes.cls.cpu().numpy() if len(r.boxes) else []
            confs = r.boxes.conf.cpu().numpy() if len(r.boxes) else []
            draw = draw_predictions(frame, boxes, classes, confs)
            cv2.imshow('Inference', draw)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        img_path = Path(src)
        if not img_path.exists():
            print('Image not found:', img_path)
            return
        results = model.predict(str(img_path), conf=args.conf, imgsz=640)
        r = results[0]
        boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else []
        classes = r.boxes.cls.cpu().numpy() if len(r.boxes) else []
        confs = r.boxes.conf.cpu().numpy() if len(r.boxes) else []
        img = cv2.imread(str(img_path))
        draw = draw_predictions(img, boxes, classes, confs)
        out_path = img_path.parent / (img_path.stem + '_pred.jpg')
        cv2.imwrite(str(out_path), draw)
        print('Saved prediction to', out_path)


if __name__ == '__main__':
    main()
