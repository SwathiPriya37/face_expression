"""
local_classifier.py

Simple PyTorch classifier for cropped face images (7 classes). Includes training and inference.

Usage:
  Train:
    python local_classifier.py --mode train --data_dir dataset/crops --epochs 20 --out_model classifier.pt

  Infer:
    python local_classifier.py --mode infer --model classifier.pt --image path/to/crop.jpg

Requires: torch, torchvision
"""
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import torch.optim as optim
from tqdm import tqdm

CLASS_NAMES = ['angry','disgust','fear','happy','neutral','sad','surprise']


def train(data_dir: Path, epochs: int, batch: int, out_model: Path, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    train_ds = datasets.ImageFolder(data_dir / 'train', transform=transform)
    val_ds = datasets.ImageFolder(data_dir / 'val', transform=transform)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=2)

    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            imgs = imgs.to(device); labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward(); optimizer.step()
            running += loss.item()
        # val
        model.eval()
        correct = 0; total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device); labels = labels.to(device)
                outputs = model(imgs)
                preds = outputs.argmax(dim=1)
                correct += (preds==labels).sum().item(); total += labels.size(0)
        acc = correct/total if total>0 else 0.0
        print(f"Epoch {epoch+1} loss={running/len(train_loader):.4f} val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), out_model)
    print('Training complete. Best val acc:', best_acc)


def infer(model_path: Path, image_path: Path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device).eval()
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    from PIL import Image
    img = Image.open(image_path).convert('RGB')
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        prob = torch.nn.functional.softmax(out, dim=1)[0]
        pred = int(prob.argmax())
    return CLASS_NAMES[pred], float(prob[pred].item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train','infer'], required=True)
    parser.add_argument('--data_dir', type=str, default='dataset/crops')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--out_model', type=str, default='classifier.pt')
    parser.add_argument('--model', type=str)
    parser.add_argument('--image', type=str)
    args = parser.parse_args()
    if args.mode == 'train':
        train(Path(args.data_dir), args.epochs, args.batch, Path(args.out_model))
    else:
        if not args.model or not args.image:
            print('Provide --model and --image for infer mode')
            return
        cls, conf = infer(Path(args.model), Path(args.image))
        print(f'Predicted: {cls} ({conf:.3f})')


if __name__ == '__main__':
    main()
