"""
crop_faces.py

Crop faces from `dataset/images/{train,val}` using `dataset/labels/{train,val}` and save to
`dataset/crops/{train,val}/{class_name}/image.jpg` for training a pure classifier.

Usage:
    python crop_faces.py --dataset_dir dataset --out_dir dataset/crops --size 224
"""
from pathlib import Path
from PIL import Image
import argparse
import shutil

CLASS_NAMES = ['angry','disgust','fear','happy','neutral','sad','surprise']


def crop_all(dataset_dir: Path, out_dir: Path, size=224):
    for split in ['train','val']:
        imgs_dir = dataset_dir / 'images' / split
        labels_dir = dataset_dir / 'labels' / split
        out_split = out_dir / split
        for img_path in imgs_dir.glob('*'):
            label_path = labels_dir / (img_path.stem + '.txt')
            if not label_path.exists():
                continue
            with open(label_path, 'r') as f:
                line = f.readline().strip()
                if not line:
                    continue
                parts = line.split()
                cls = int(parts[0])
                cx, cy, w, h = map(float, parts[1:5])
            with Image.open(img_path) as im:
                iw, ih = im.size
                x1 = int((cx - w/2) * iw)
                y1 = int((cy - h/2) * ih)
                x2 = int((cx + w/2) * iw)
                y2 = int((cy + h/2) * ih)
                # clip
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(iw, x2); y2 = min(ih, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = im.crop((x1, y1, x2, y2)).resize((size, size))
                dst = out_split / CLASS_NAMES[cls]
                dst.mkdir(parents=True, exist_ok=True)
                out_file = dst / img_path.name
                crop.save(out_file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', type=str, default='dataset')
    parser.add_argument('--out_dir', type=str, default='dataset/crops')
    parser.add_argument('--size', type=int, default=224)
    args = parser.parse_args()
    crop_all(Path(args.dataset_dir), Path(args.out_dir), args.size)


if __name__ == '__main__':
    main()
