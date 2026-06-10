"""
train.py — Fine-tune EfficientNet-B4 for DeepFake Detection
============================================================
Dataset expected layout (compatible with FaceForensics++, DFDC, Celeb-DF):

    data/
      train/
        real/   *.jpg / *.png
        fake/   *.jpg / *.png
      val/
        real/
        fake/

Usage:
    python train.py --data_dir data/ --epochs 20 --batch_size 32 --lr 2e-4

The script saves the best checkpoint to  checkpoints/best_model.pt
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, classification_report
import timm
from tqdm import tqdm

from models.detector import DeepFakeDetector, IMG_SIZE, MEAN, STD


# ──────────────────────────────────────────────
# Augmentation pipelines
# ──────────────────────────────────────────────

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
    transforms.RandomErasing(p=0.2),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


# ──────────────────────────────────────────────
# Dataset + balanced sampler
# ──────────────────────────────────────────────

def get_loaders(data_dir: str, batch_size: int, num_workers: int = 4):
    train_ds = datasets.ImageFolder(
        os.path.join(data_dir, "train"), transform=train_transform
    )
    val_ds = datasets.ImageFolder(
        os.path.join(data_dir, "val"), transform=val_transform
    )

    # Balanced sampler for imbalanced datasets
    class_counts = np.bincount(train_ds.targets)
    weights = 1.0 / class_counts[train_ds.targets]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    print(f"[Data] Train: {len(train_ds)}  Val: {len(val_ds)}")
    print(f"[Data] Classes: {train_ds.class_to_idx}")
    return train_loader, val_loader


# ──────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in tqdm(loader, desc="Train", leave=False):
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.float().unsqueeze(1).to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            preds = model(imgs)
            loss  = criterion(preds, labels)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * imgs.size(0)
        correct    += ((preds >= 0.5).float() == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_probs, all_labels = [], []

    for imgs, labels in tqdm(loader, desc="Val  ", leave=False):
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.float().unsqueeze(1).to(device, non_blocking=True)

        preds = model(imgs)
        loss  = criterion(preds, labels)

        total_loss += loss.item() * imgs.size(0)
        correct    += ((preds >= 0.5).float() == labels).sum().item()
        total      += imgs.size(0)
        all_probs.extend(preds.cpu().numpy().flatten())
        all_labels.extend(labels.cpu().numpy().flatten())

    auc = roc_auc_score(all_labels, all_probs)
    return total_loss / total, correct / total, auc


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default="data/")
    parser.add_argument("--epochs",     type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr",         type=float, default=2e-4)
    parser.add_argument("--workers",    type=int, default=4)
    parser.add_argument("--ckpt_dir",   default="checkpoints/")
    args = parser.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    train_loader, val_loader = get_loaders(args.data_dir, args.batch_size, args.workers)

    model = DeepFakeDetector(pretrained=True).to(device)

    # Two-phase training: freeze backbone first, then unfreeze
    for param in model.backbone.parameters():
        param.requires_grad = False

    criterion = nn.BCELoss()
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler    = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_auc = 0.0
    unfreeze_epoch = max(1, args.epochs // 5)  # unfreeze after ~20% of training

    for epoch in range(1, args.epochs + 1):
        # Unfreeze backbone partway through
        if epoch == unfreeze_epoch:
            print("[Train] Unfreezing backbone…")
            for param in model.backbone.parameters():
                param.requires_grad = True
            optimizer = AdamW(model.parameters(), lr=args.lr * 0.1, weight_decay=1e-4)
            scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs - epoch)

        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        vl_loss, vl_acc, vl_auc = val_epoch(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{args.epochs}  "
            f"tr_loss={tr_loss:.4f}  tr_acc={tr_acc:.4f}  "
            f"vl_loss={vl_loss:.4f}  vl_acc={vl_acc:.4f}  AUC={vl_auc:.4f}  "
            f"({elapsed:.0f}s)"
        )

        if vl_auc > best_auc:
            best_auc = vl_auc
            ckpt_path = os.path.join(args.ckpt_dir, "best_model.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  ✓ Saved best model  AUC={best_auc:.4f}")

    print(f"\n[Done] Best validation AUC: {best_auc:.4f}")
    print(f"[Done] Checkpoint saved at {args.ckpt_dir}/best_model.pt")


if __name__ == "__main__":
    main()
