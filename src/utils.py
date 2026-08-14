"""
Utility classes and functions shared across all modules.
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import cfg


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"[Device] CUDA — {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
        print("[Device] Apple MPS")
    else:
        dev = torch.device("cpu")
        print("[Device] CPU (training may be slow)")
    return dev


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger(name: str = "ai_detector", log_file: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# ---------------------------------------------------------------------------
# Running average
# ---------------------------------------------------------------------------

class AverageMeter:
    """Computes and stores a running average."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """
    Stops training when validation loss has not improved for `patience` epochs.
    """

    def __init__(self, patience: int = 8, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")

    def __call__(self, val_loss: float) -> bool:
        """Returns True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


# ---------------------------------------------------------------------------
# Checkpoint management
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    stage: int,
):
    ckpt_dir = Path(cfg.train.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "epoch": epoch,
        "stage": stage,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "metrics": metrics,
    }
    # Stage-specific file — preserves Stage 1 best even after Stage 2 starts
    stage_path = ckpt_dir / f"best_model_stage{stage}.pth"
    torch.save(ckpt, stage_path)
    # Always keep best_model.pth pointing to the overall best (last saved)
    best_path = ckpt_dir / cfg.train.best_model_name
    torch.save(ckpt, best_path)


def load_checkpoint(
    model: nn.Module,
    path: str,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    if optimizer and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    print(f"[Checkpoint] Loaded from {path}  (epoch {ckpt['epoch']}, stage {ckpt['stage']})")
    return ckpt


# ---------------------------------------------------------------------------
# Metric tracker (stores full training history for plotting)
# ---------------------------------------------------------------------------

class MetricTracker:
    """Stores per-epoch metrics for both training stages."""

    def __init__(self):
        self.history: Dict[int, Dict] = {}

    def update(
        self,
        stage: int,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
    ):
        if stage not in self.history:
            self.history[stage] = {
                "train_loss": [], "val_loss": [],
                "train_acc": [], "val_acc": [],
            }
        h = self.history[stage]
        h["train_loss"].append(train_metrics["loss"])
        h["val_loss"].append(val_metrics["loss"])
        h["train_acc"].append(train_metrics["accuracy"])
        h["val_acc"].append(val_metrics["accuracy"])

    def save(self, path: str):
        # Convert to JSON-serialisable format
        out = {str(k): v for k, v in self.history.items()}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[Saved] Metrics history -> {path}")


# ---------------------------------------------------------------------------
# Frequency spectrum analysis (standalone visualisation)
# ---------------------------------------------------------------------------

def compare_fft_spectra(
    real_paths,
    ai_paths,
    n: int = 4,
    save_path: Optional[str] = None,
):
    """
    Visualise and compare FFT magnitude spectra of real vs AI images.
    Helps validate the theoretical assumption that AI images leave
    distinct spectral fingerprints.
    """
    from PIL import Image
    from .dataset import compute_fft_magnitude

    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))

    for col, (paths, row_label) in enumerate([(real_paths[:n], "Real"), (ai_paths[:n], "AI")]):
        for row_idx, img_path in enumerate(paths):
            if row_idx >= n:
                break
            img = np.array(Image.open(img_path).convert("RGB").resize((224, 224)))
            fft_mag = compute_fft_magnitude(img)

            ax = axes[0 if row_label == "Real" else 1][row_idx]
            ax.imshow(fft_mag, cmap="inferno", vmin=0, vmax=1)
            ax.set_title(f"{row_label} #{row_idx + 1}", fontsize=10)
            ax.axis("off")

    axes[0][0].set_ylabel("Real Images", fontsize=12, rotation=0, labelpad=60)
    axes[1][0].set_ylabel("AI Images", fontsize=12, rotation=0, labelpad=60)
    plt.suptitle(
        "FFT Magnitude Spectra: Real vs AI Images\n"
        "(Brighter = higher energy at that frequency)",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Saved] FFT comparison -> {save_path}")
    plt.close()
