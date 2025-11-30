"""
train.py

Unified training script. Supports two modes:
- YOLO training (Ultralytics) using `data.yaml`.
- Local classifier training (ResNet18) using crop dataset at `dataset/crops`.

Examples:
  python train.py --mode yolo --data data.yaml --epochs 50
  python train.py --mode classifier --data_dir dataset/crops --epochs 20 --out_model classifier.pt
"""
import argparse
from pathlib import Path


def train_yolo(data: str, model: str = 'yolov8n.pt', epochs: int = 50, imgsz: int = 640, batch: int = 16, name: str = 'expr_yolo'):
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise RuntimeError('ultralytics package not installed. Run `pip install ultralytics`.')
    y = YOLO(model)
    print(f'Training YOLO model {model} on {data} for {epochs} epochs...')
    y.train(data=data, epochs=epochs, imgsz=imgsz, batch=batch, name=name)


def train_classifier(data_dir: str, epochs: int = 20, batch: int = 32, out_model: str = 'classifier.pt'):
    # Reuse local_classifier.py logic
    from local_classifier import train as classifier_train
    classifier_train(Path(data_dir), epochs, batch, Path(out_model))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['yolo', 'classifier'], required=True)
    parser.add_argument('--data', type=str, default='data.yaml', help='YOLO data.yaml')
    parser.add_argument('--model', type=str, default='yolov8n.pt')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--name', type=str, default='expr_yolo')
    parser.add_argument('--data_dir', type=str, default='dataset/crops')
    parser.add_argument('--out_model', type=str, default='classifier.pt')
    args = parser.parse_args()

    if args.mode == 'yolo':
        train_yolo(args.data, args.model, args.epochs, args.imgsz, args.batch, args.name)
    else:
        train_classifier(args.data_dir, args.epochs, args.batch, args.out_model)


if __name__ == '__main__':
    main()
