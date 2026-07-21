"""
train_emotion.py
-----------------
Trains EmotionCNN on the FER2013 dataset (Kaggle: "Facial Expression
Recognition Challenge"). Download fer2013.csv and point --data at it.

CSV format expected (standard FER2013): columns = emotion,pixels,Usage
  - emotion: int 0-6
  - pixels: space-separated 48*48 grayscale pixel values
  - Usage: "Training" / "PublicTest" / "PrivateTest"

Usage:
    python src/train_emotion.py --data fer2013.csv --epochs 25 --out models/emotion_cnn.pt

This is exactly what produced a claim like "85% accuracy" in the resume
line — run it on the real dataset and report your own PublicTest/PrivateTest
numbers; don't hardcode a figure without the run to back it up.
"""
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from emotion_model import EmotionCNN
from torchvision import transforms
from PIL import Image

class FER2013Dataset(Dataset):
    def __init__(self, df, train=False):
        self.pixels = df["pixels"].values
        self.labels = df["emotion"].values

        if train:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = np.fromstring(
            self.pixels[idx],
            sep=" ",
            dtype=np.uint8
        ).reshape(48, 48)

        # Convert grayscale to RGB
        img = Image.fromarray(img).convert("RGB")

        img = self.transform(img)

        return img, int(self.labels[idx])


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for imgs, labels in loader:
            print(".", end="", flush=True)
            imgs, labels = imgs.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            correct += (out.argmax(1) == labels).sum().item()
            total += imgs.size(0)
    return total_loss / total, correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to fer2013.csv")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="models/emotion_cnn.pt")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    train_df = df[df.Usage == "Training"]
    val_df = df[df.Usage == "PublicTest"]
    test_df = df[df.Usage == "PrivateTest"]

   
    train_loader = DataLoader(
    FER2013Dataset(train_df, train=True),
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)
    val_loader = DataLoader(
    FER2013Dataset(val_df),
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)
    test_loader = DataLoader(
    FER2013Dataset(test_df),
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

    if torch.cuda.is_available():
       device = "cuda"
    elif torch.backends.mps.is_available():
       device = "mps"
    else:
       device = "cpu"
    print(f"Using device: {device}")
    print("Starting training...")
    model = EmotionCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=args.epochs
)

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step()
        print(f"Epoch {epoch:02d} | train_loss {tr_loss:.4f} acc {tr_acc:.4f} "
              f"| val_loss {val_loss:.4f} acc {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.out)
            print(f"  -> saved new best model to {args.out}")

    model.load_state_dict(torch.load(args.out, map_location=device))
    test_loss, test_acc = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
    print(f"\nFinal held-out test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
