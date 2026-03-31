#!/usr/bin/env python3
"""
Training Pipeline for the Gesture CNN
======================================
Usage:
    python3 train.py

Expects images in:
    data/up/    data/down/    data/left/    data/right/

Pipeline:
    1. Load images via ImageFolder (Resize→Grayscale→Tensor→Normalize).
    2. 80 / 20 train / validation split.
    3. Train for N epochs with CrossEntropyLoss + Adam.
    4. Save the best model (by validation accuracy) to gesture_model.pth.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import GestureCNN

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gesture_model.pth")
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-3
TRAIN_RATIO = 0.8
IMG_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),                       # [0, 255] → [0, 1]
    transforms.Normalize(mean=[0.5], std=[0.5]),  # [0, 1]  → [-1, 1]
])

# ---------------------------------------------------------------------------
# Dataset & loaders
# ---------------------------------------------------------------------------
def get_loaders():
    dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    print(f"Classes detected : {dataset.classes}")
    print(f"Class→index map  : {dataset.class_to_idx}")
    print(f"Total images     : {len(dataset)}")

    train_size = int(TRAIN_RATIO * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train():
    train_loader, val_loader = get_loaders()

    model = GestureCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # --- Train ---
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        # --- Validate ---
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = 100.0 * val_correct / val_total

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}]  "
            f"Train Loss: {train_loss:.4f}  "
            f"Train Acc: {train_acc:6.2f}%  "
            f"Val Acc: {val_acc:6.2f}%"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  ↳ Best model saved ({val_acc:.2f}%)")

    print(f"\nTraining complete. Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train()
