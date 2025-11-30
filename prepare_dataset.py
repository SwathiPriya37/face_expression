"""
prepare_dataset.py

Detect faces in the per-class folders, create YOLO-format labels, and split into train/val.

Usage:
    python prepare_dataset.py --src_dir face_expression --out_dir dataset --val_split 0.2

Requires: facenet-pytorch, pillow, opencv-python, tqdm
"""
import argparse
from pathlib import Path
import shutil
from facenet_pytorch import MTCNN
from PIL import Image
import numpy as np
from tqdm import tqdm

CLASS_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']


def detect_face(mtcnn, img_path: Path):
    img = Image.open(img_path).convert('RGB')
    boxes, probs = mtcnn.detect(img)
    if boxes is None:
        return None
    # choose the largest box (area)
    areas = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes]
    idx = int(np.argmax(areas))
    return boxes[idx]


def save_yolo_label(label_path: Path, box, img_w, img_h, class_idx):
    # box = [x1, y1, x2, y2]
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with open(label_path, 'w') as f:
        f.write(f"{class_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def prepare(src_dir: Path, out_dir: Path, val_split: float = 0.2, min_conf=0.5):
    mtcnn = MTCNN(keep_all=True)
    images_out = out_dir / 'images'
    labels_out = out_dir / 'labels'
    for cls_idx, cls in enumerate(CLASS_NAMES):
        src_cls_dir = src_dir / cls
        if not src_cls_dir.exists():
            print(f"Warning: {src_cls_dir} does not exist, skipping")
            continue
        imgs = sorted([p for p in src_cls_dir.glob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')])
        n_val = int(len(imgs) * val_split)
        for i, img_path in enumerate(tqdm(imgs, desc=f"Processing {cls}")):
            subset = 'val' if i < n_val else 'train'
            target_img_dir = images_out / subset
            target_label_dir = labels_out / subset
            target_img_dir.mkdir(parents=True, exist_ok=True)
            target_label_dir.mkdir(parents=True, exist_ok=True)
            dest_img = target_img_dir / img_path.name
            shutil.copy2(img_path, dest_img)

            # detect face and write label
            try:
                box = detect_face(mtcnn, dest_img)
            except Exception as e:
                print(f"Detection error on {img_path}: {e}")
                box = None
            if box is None:
                # fallback: full image box
                with Image.open(dest_img) as im:
                    w, h = im.size
                box = [0, 0, w, h]
            else:
                with Image.open(dest_img) as im:
                    w, h = im.size
            label_file = target_label_dir / (dest_img.stem + '.txt')
            save_yolo_label(label_file, box, w, h, cls_idx)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src_dir', type=str, default='face_expression')
    parser.add_argument('--out_dir', type=str, default='dataset')
    parser.add_argument('--val_split', type=float, default=0.2)
    args = parser.parse_args()
    prepare(Path(args.src_dir), Path(args.out_dir), args.val_split)


if __name__ == '__main__':
    main()
