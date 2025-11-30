"""
train_yolo.py

Train a YOLOv8 model using the Ultralytics package on the prepared dataset.

Usage:
    python train_yolo.py --data data.yaml --epochs 50 --imgsz 640 --batch 16

Requires: ultralytics, torch
"""
from ultralytics import YOLO
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data.yaml')
    parser.add_argument('--model', type=str, default='yolov8n.pt')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--name', type=str, default='expr_yolo')
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, name=args.name)


if __name__ == '__main__':
    main()
