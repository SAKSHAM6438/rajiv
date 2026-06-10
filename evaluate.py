"""
evaluate.py — Evaluate a trained DeepFake detector checkpoint
=============================================================
Usage:
    python evaluate.py --data_dir data/val/ --weights checkpoints/best_model.pt

Outputs:
    • Classification report (precision, recall, F1)
    • ROC-AUC score
    • Confusion matrix saved to reports/confusion_matrix.png
    • ROC curve saved to reports/roc_curve.png
"""

import argparse
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay,
)
from tqdm import tqdm

from models.detector import DeepFakeDetector, IMG_SIZE, MEAN, STD, load_model

# ── Colours (matching app.py aesthetic) ──
BG      = "#0D1117"
PANEL   = "#161B22"
TEXT    = "#E6EDF3"
REAL_C  = "#00E5A0"
FAKE_C  = "#FF3B5C"
WARN_C  = "#FFB700"

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


@torch.no_grad()
def run_evaluation(model, loader, device, threshold=0.5):
    model.eval()
    all_probs, all_labels = [], []

    for imgs, labels in tqdm(loader, desc="Evaluating"):
        imgs = imgs.to(device)
        probs = model(imgs).cpu().numpy().flatten()
        all_probs.extend(probs)
        all_labels.extend(labels.numpy())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)
    preds      = (all_probs >= threshold).astype(int)
    return all_labels, all_probs, preds


def plot_confusion_matrix(labels, preds, save_path):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(5, 4), facecolor=BG)
    ax.set_facecolor(PANEL)

    im = ax.imshow(cm, cmap="RdYlGn", vmin=0)
    plt.colorbar(im, ax=ax)

    class_names = ["Real", "Fake"]
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(class_names, color=TEXT, fontsize=12)
    ax.set_yticklabels(class_names, color=TEXT, fontsize=12)
    ax.set_xlabel("Predicted", color=TEXT, fontsize=11)
    ax.set_ylabel("Actual",    color=TEXT, fontsize=11)
    ax.set_title("Confusion Matrix", color=TEXT, fontsize=13, fontweight="bold")
    ax.tick_params(colors=TEXT)

    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, str(val), ha="center", va="center",
                color=TEXT, fontsize=16, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()
    print(f"[Eval] Confusion matrix → {save_path}")


def plot_roc_curve(labels, probs, auc, save_path):
    fpr, tpr, _ = roc_curve(labels, probs)

    fig, ax = plt.subplots(figsize=(6, 5), facecolor=BG)
    ax.set_facecolor(PANEL)
    ax.plot(fpr, tpr, color=FAKE_C, linewidth=2.5,
            label=f"ROC  (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#484F58", linewidth=1)
    ax.fill_between(fpr, tpr, alpha=0.12, color=FAKE_C)

    ax.set_xlabel("False Positive Rate", color=TEXT, fontsize=11)
    ax.set_ylabel("True Positive Rate",  color=TEXT, fontsize=11)
    ax.set_title("ROC Curve", color=TEXT, fontsize=13, fontweight="bold")
    ax.tick_params(colors=TEXT)
    ax.spines["bottom"].set_color("#30363D")
    ax.spines["left"].set_color("#30363D")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(facecolor=PANEL, edgecolor="#30363D",
              labelcolor=TEXT, fontsize=11)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.01])
    ax.grid(True, color="#21262D", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()
    print(f"[Eval] ROC curve → {save_path}")


def plot_score_distribution(labels, probs, save_path):
    real_probs = probs[labels == 0]
    fake_probs = probs[labels == 1]

    fig, ax = plt.subplots(figsize=(7, 4), facecolor=BG)
    ax.set_facecolor(PANEL)

    bins = np.linspace(0, 1, 40)
    ax.hist(real_probs, bins=bins, color=REAL_C, alpha=0.75,
            label=f"Real  (n={len(real_probs)})", edgecolor="#0D1117")
    ax.hist(fake_probs, bins=bins, color=FAKE_C, alpha=0.75,
            label=f"Fake  (n={len(fake_probs)})", edgecolor="#0D1117")
    ax.axvline(0.5, color=WARN_C, linestyle="--", linewidth=1.5,
               label="Threshold = 0.50")

    ax.set_xlabel("Fake Probability Score", color=TEXT, fontsize=11)
    ax.set_ylabel("Count",                  color=TEXT, fontsize=11)
    ax.set_title("Score Distribution by Class", color=TEXT, fontsize=13, fontweight="bold")
    ax.tick_params(colors=TEXT)
    ax.spines["bottom"].set_color("#30363D")
    ax.spines["left"].set_color("#30363D")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(facecolor=PANEL, edgecolor="#30363D", labelcolor=TEXT, fontsize=10)
    ax.grid(True, color="#21262D", alpha=0.5, axis="y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()
    print(f"[Eval] Score distribution → {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default="data/val/")
    parser.add_argument("--weights",    default="checkpoints/best_model.pt")
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--threshold",  type=float, default=0.50)
    parser.add_argument("--workers",    type=int,   default=4)
    parser.add_argument("--report_dir", default="reports/")
    args = parser.parse_args()

    os.makedirs(args.report_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    # Dataset
    dataset = datasets.ImageFolder(args.data_dir, transform=val_transform)
    loader  = DataLoader(dataset, batch_size=args.batch_size,
                         shuffle=False, num_workers=args.workers)
    print(f"[Data] {len(dataset)} samples  Classes: {dataset.class_to_idx}")

    # Model
    weights = args.weights if os.path.exists(args.weights) else None
    if not weights:
        print("[Warning] No checkpoint found — using ImageNet backbone only.")
    model = load_model(weights_path=weights, device=device)

    # Run
    labels, probs, preds = run_evaluation(model, loader, device, args.threshold)
    auc = roc_auc_score(labels, probs)

    # Print report
    print("\n" + "="*52)
    print("  DEEPFAKE DETECTION — EVALUATION REPORT")
    print("="*52)
    print(classification_report(
        labels, preds, target_names=["Real", "Fake"], digits=4
    ))
    print(f"  ROC-AUC Score : {auc:.4f}")
    print(f"  Threshold     : {args.threshold}")
    print(f"  Samples       : {len(labels)}")
    print("="*52 + "\n")

    # Save plots
    plot_confusion_matrix(
        labels, preds,
        os.path.join(args.report_dir, "confusion_matrix.png")
    )
    plot_roc_curve(
        labels, probs, auc,
        os.path.join(args.report_dir, "roc_curve.png")
    )
    plot_score_distribution(
        labels, probs,
        os.path.join(args.report_dir, "score_distribution.png")
    )

    # Save summary txt
    summary_path = os.path.join(args.report_dir, "eval_summary.txt")
    with open(summary_path, "w") as f:
        f.write("DEEPFAKE DETECTION — EVALUATION SUMMARY\n")
        f.write("="*44 + "\n")
        f.write(classification_report(labels, preds,
                target_names=["Real", "Fake"], digits=4))
        f.write(f"\nROC-AUC: {auc:.4f}\n")
        f.write(f"Threshold: {args.threshold}\n")
        f.write(f"Samples: {len(labels)}\n")
    print(f"[Eval] Summary saved → {summary_path}")


if __name__ == "__main__":
    main()
