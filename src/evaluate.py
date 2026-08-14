"""
Comprehensive evaluation module.

Metrics computed:
  • Accuracy, Precision, Recall, F1-score  (macro & per-class)
  • ROC-AUC  (binary)
  • Confusion matrix  (normalised + raw)
  • Overfitting gap analysis  (train vs val curves)
  • Per-confidence analysis  (calibration)
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    classification_report,
)

from .config import cfg
from .utils import get_device


# ---------------------------------------------------------------------------
# Prediction collection
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run model on loader and collect predictions.

    Returns:
        y_true:  [N]       integer ground truth labels
        y_pred:  [N]       integer predicted labels
        y_prob:  [N, C]    softmax probabilities
    """
    model.eval()
    all_true, all_pred, all_prob = [], [], []

    for spatial, freq, labels in loader:
        spatial = spatial.to(device, non_blocking=True)
        freq = freq.to(device, non_blocking=True)

        logits = model(spatial, freq)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()

        all_true.append(labels.numpy())
        all_pred.append(preds)
        all_prob.append(probs)

    return (
        np.concatenate(all_true),
        np.concatenate(all_pred),
        np.concatenate(all_prob, axis=0),
    )


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    if class_names is None:
        class_names = cfg.data.classes   # ["real", "ai"]

    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    # Binary ROC-AUC (probability of positive class = AI = index 1)
    try:
        auc = roc_auc_score(y_true, y_prob[:, 1])
    except ValueError:
        auc = float("nan")

    # Per-class F1
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)

    metrics = {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "roc_auc": auc,
    }
    for i, name in enumerate(class_names):
        metrics[f"f1_{name}"] = f1_per_class[i] if i < len(f1_per_class) else float("nan")

    return metrics


def print_metrics(metrics: Dict[str, float], split: str = "test"):
    border = "=" * 50
    print(f"\n{border}")
    print(f"  Evaluation Results — {split.upper()}")
    print(border)
    for k, v in metrics.items():
        print(f"  {k:<28} {v:.4f}")
    print(border)


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    normalise: bool = True,
):
    if class_names is None:
        class_names = cfg.data.classes

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, data, title in zip(
        axes,
        [cm, cm_norm],
        ["Confusion Matrix (Raw Counts)", "Confusion Matrix (Normalised)"],
    ):
        sns.heatmap(
            data,
            annot=True,
            fmt=".2f" if data.dtype == float else "d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            linewidths=0.5,
        )
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label", fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Saved] Confusion matrix -> {save_path}")
    plt.close()


# ---------------------------------------------------------------------------
# ROC curve
# ---------------------------------------------------------------------------

def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: Optional[str] = None,
):
    fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
    auc = roc_auc_score(y_true, y_prob[:, 1])

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="steelblue", lw=2, label=f"ROC (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1)
    plt.fill_between(fpr, tpr, alpha=0.08, color="steelblue")
    plt.xlabel("False Positive Rate", fontsize=13)
    plt.ylabel("True Positive Rate", fontsize=13)
    plt.title("ROC Curve — AI Image Detection", fontsize=14, fontweight="bold")
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Saved] ROC curve -> {save_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Training curve
# ---------------------------------------------------------------------------

def plot_training_curves(tracker, save_path: Optional[str] = None):
    """
    Plot loss & accuracy curves for both stages.
    Also renders the train–val gap to surface overfitting.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors = {"train": "#2196F3", "val": "#F44336"}

    for stage_idx, stage in enumerate([1, 2]):
        if stage not in tracker.history:
            continue
        h = tracker.history[stage]
        epochs = list(range(1, len(h["train_loss"]) + 1))

        # Loss
        ax = axes[stage_idx][0]
        ax.plot(epochs, h["train_loss"], color=colors["train"], label="Train", lw=2)
        ax.plot(epochs, h["val_loss"], color=colors["val"], label="Val", lw=2)
        ax.fill_between(
            epochs,
            h["train_loss"],
            h["val_loss"],
            alpha=0.1,
            color="orange",
            label="Gap (overfitting risk)",
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Stage {stage} — Loss", fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Accuracy
        ax = axes[stage_idx][1]
        ax.plot(epochs, h["train_acc"], color=colors["train"], label="Train", lw=2)
        ax.plot(epochs, h["val_acc"], color=colors["val"], label="Val", lw=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Stage {stage} — Accuracy", fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)

    plt.suptitle("Training Dynamics — Dual-Branch AI Detector", fontsize=15, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Saved] Training curves -> {save_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Confidence histogram
# ---------------------------------------------------------------------------

def plot_confidence_histogram(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: Optional[str] = None,
):
    """Visualise model calibration and uncertainty."""
    conf_real = y_prob[y_true == 0, 0]   # confidence of "real" for true-real
    conf_ai = y_prob[y_true == 1, 1]      # confidence of "ai" for true-ai

    plt.figure(figsize=(9, 5))
    bins = np.linspace(0, 1, 25)
    plt.hist(conf_real, bins=bins, alpha=0.6, label="Real images (P(real))", color="#4CAF50")
    plt.hist(conf_ai, bins=bins, alpha=0.6, label="AI images (P(ai))", color="#F44336")
    plt.axvline(0.5, color="black", linestyle="--", lw=1.5, label="Decision boundary")
    plt.xlabel("Model Confidence", fontsize=13)
    plt.ylabel("Count", fontsize=13)
    plt.title("Prediction Confidence Distribution", fontsize=14, fontweight="bold")
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Saved] Confidence histogram -> {save_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    split: str = "test",
    device: Optional[torch.device] = None,
    plots_dir: str = cfg.plots_dir,
) -> Dict[str, float]:
    if device is None:
        device = get_device()

    y_true, y_pred, y_prob = collect_predictions(model, loader, device)

    metrics = compute_metrics(y_true, y_pred, y_prob)
    print_metrics(metrics, split)

    # Full sklearn classification report
    print("\nDetailed Classification Report:")
    print(classification_report(y_true, y_pred, target_names=cfg.data.classes))

    plots = Path(plots_dir)
    plots.mkdir(parents=True, exist_ok=True)

    plot_confusion_matrix(
        y_true, y_pred,
        save_path=str(plots / f"confusion_matrix_{split}.png")
    )
    try:
        plot_roc_curve(
            y_true, y_prob,
            save_path=str(plots / f"roc_curve_{split}.png")
        )
    except ValueError as e:
        print(f"[WARN] ROC curve skipped: {e}")

    plot_confidence_histogram(
        y_true, y_prob,
        save_path=str(plots / f"confidence_hist_{split}.png")
    )

    return metrics
