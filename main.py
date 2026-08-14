"""
Main entry point for the AI Image Detection system.

Usage:
    # 1) Download data
    python download_data.py

    # 2) Train (full pipeline: Stage 1 + Stage 2 + evaluation + Grad-CAM)
    python main.py --mode train

    # 3) Evaluate a saved checkpoint
    python main.py --mode eval --checkpoint outputs/checkpoints/best_model.pth

    # 4) Generate Grad-CAM for a single image
    python main.py --mode gradcam --image path/to/image.jpg

    # 5) Analyse FFT spectra (diagnostic)
    python main.py --mode fft_analysis
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import argparse
import sys
from pathlib import Path

import torch

from src.config import cfg
from src.utils import get_device, setup_logger, load_checkpoint
from src.dataset import build_dataloaders
from src.model import DualBranchDetector, count_parameters
from src.train import train
from src.evaluate import evaluate, plot_training_curves
from src.gradcam import run_gradcam_analysis, run_missed_deepfake_analysis


def parse_args():
    p = argparse.ArgumentParser(description="AI Image Detection — Dual-Branch Hybrid System")
    p.add_argument(
        "--mode",
        choices=["train", "eval", "gradcam", "missed_deepfake", "fft_analysis"],
        default="train",
        help="Operating mode",
    )
    p.add_argument("--checkpoint", type=str, default=None, help="Path to .pth checkpoint")
    p.add_argument("--stage", type=int, default=None, choices=[1, 2],
                   help="Start from specific stage: --stage 2 resumes from best_model_stage1.pth")
    p.add_argument("--image", type=str, default=None, help="Image path for single-image Grad-CAM")
    p.add_argument("--data_root", type=str, default=cfg.data.data_root)
    p.add_argument("--n_gradcam", type=int, default=16, help="Number of Grad-CAM visualisations")
    return p.parse_args()


def print_banner():
    print("\n" + "=" * 64)
    print("  AI-Generated Image Detector -- Dual-Branch Architecture")
    print("  Spatial (EfficientNet-B3) + Frequency (SpectralCNN 4-ch)")
    print("  Cross-Attention Fusion + SupCon + TTA + Grad-CAM")
    print("=" * 64 + "\n")


def mode_train(args, device):
    logger = setup_logger(log_file="outputs/training.log")
    logger.info("Starting training pipeline ...")

    loaders = build_dataloaders(data_root=args.data_root)
    if "train" not in loaders or "val" not in loaders:
        print("[ERROR] train/ or val/ split missing. Run download_data.py first.")
        sys.exit(1)

    # Train
    start_stage = args.stage or 1
    model, tracker = train(loaders["train"], loaders["val"], device=device, start_stage=start_stage)

    # Save metric history
    tracker.save("outputs/metrics_history.json")

    # Plot training curves
    plot_training_curves(tracker, save_path="outputs/plots/training_curves.png")

    # Evaluate on val and test sets
    print("\n--- Validation Set ---")
    val_metrics = evaluate(model, loaders["val"], split="val", device=device)

    if "test" in loaders:
        print("\n--- Test Set ---")
        test_metrics = evaluate(model, loaders["test"], split="test", device=device)

    # Grad-CAM analysis on test set
    if "test" in loaders:
        print(f"\n--- Grad-CAM ({args.n_gradcam} samples) ---")
        run_gradcam_analysis(
            model=model,
            loader=loaders["test"],
            device=device,
            n_samples=args.n_gradcam,
            save_dir=cfg.gradcam_dir,
        )

    print("\n  All outputs saved to outputs/")


def mode_eval(args, device):
    ckpt_path = args.checkpoint or str(
        Path(cfg.train.checkpoint_dir) / cfg.train.best_model_name
    )
    if not Path(ckpt_path).exists():
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    model = DualBranchDetector(freeze_backbone=False).to(device)
    load_checkpoint(model, ckpt_path, device)

    loaders = build_dataloaders(data_root=args.data_root)
    for split in ("val", "test"):
        if split in loaders:
            print(f"\n─── {split.capitalize()} Set ───")
            evaluate(model, loaders[split], split=split, device=device)


def mode_gradcam(args, device):
    """Generate Grad-CAM for a single external image."""
    if args.image is None:
        # Fall back to batch analysis from test set
        model = DualBranchDetector(freeze_backbone=False).to(device)
        ckpt = args.checkpoint or str(
            Path(cfg.train.checkpoint_dir) / cfg.train.best_model_name
        )
        load_checkpoint(model, ckpt, device)
        loaders = build_dataloaders(data_root=args.data_root)
        if "test" in loaders:
            run_gradcam_analysis(model, loaders["test"], device, args.n_gradcam)
        return

    from PIL import Image
    import numpy as np
    from src.dataset import get_spatial_transforms, FFTTransform
    from src.gradcam import visualise_gradcam

    model = DualBranchDetector(freeze_backbone=False).to(device)
    ckpt = args.checkpoint or str(Path(cfg.train.checkpoint_dir) / cfg.train.best_model_name)
    load_checkpoint(model, ckpt, device)

    img = Image.open(args.image).convert("RGB")
    spatial_tfm = get_spatial_transforms("val")
    fft_tfm = FFTTransform()

    spatial = spatial_tfm(img).unsqueeze(0).to(device)
    freq = fft_tfm(img).unsqueeze(0).to(device)

    visualise_gradcam(
        model=model,
        spatial_tensor=spatial,
        freq_tensor=freq,
        true_label=1,   # unknown — placeholder
        save_path="outputs/gradcam/single_image_gradcam.png",
        device=device,
    )


def mode_missed_deepfake(args, device):
    """
    Diagnostic Grad-CAM for deepfakes misclassified as real.
    Produces:
      - outputs/gradcam_missed_deepfake/missed_NNNN_*.png  (6-panel dual-class Grad-CAM)
      - outputs/gradcam_missed_deepfake/alpha_comparison.png  (cross-attention TP vs FN)
    """
    ckpt_path = args.checkpoint or str(
        Path(cfg.train.checkpoint_dir) / cfg.train.best_model_name
    )
    if not Path(ckpt_path).exists():
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    model = DualBranchDetector(freeze_backbone=False).to(device)
    load_checkpoint(model, ckpt_path, device)

    loaders = build_dataloaders(data_root=args.data_root)
    loader = loaders.get("test") or loaders.get("val")
    if loader is None:
        print("[ERROR] No test or val split found.")
        sys.exit(1)

    stats = run_missed_deepfake_analysis(
        model=model,
        loader=loader,
        device=device,
        n_samples=args.n_gradcam,
        save_dir="outputs/gradcam_missed_deepfake",
    )
    print("\nAll outputs saved to outputs/gradcam_missed_deepfake/")
    return stats


def mode_fft_analysis(args):
    """Visualise FFT spectra of real vs AI images for diagnostic purposes."""
    from src.utils import compare_fft_spectra

    processed = Path(args.data_root)
    real_paths = list((processed / "test" / "real").glob("*.jpg"))[:4]
    ai_paths = list((processed / "test" / "ai").glob("*.jpg"))[:4]

    if not real_paths or not ai_paths:
        print("[WARN] Not enough test images. Try running after download_data.py")
        return

    compare_fft_spectra(
        real_paths=real_paths,
        ai_paths=ai_paths,
        n=4,
        save_path="outputs/plots/fft_comparison.png",
    )
    print("  FFT comparison saved to outputs/plots/fft_comparison.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print_banner()
    args = parse_args()
    device = get_device()

    # Ensure output directories exist
    for d in [cfg.output_dir, cfg.plots_dir, cfg.gradcam_dir, cfg.train.checkpoint_dir]:
        Path(d).mkdir(parents=True, exist_ok=True)

    # Print model summary
    if args.mode == "train":
        model = DualBranchDetector(freeze_backbone=True)
        total, trainable = count_parameters(model)
        print(f"Model: {cfg.model.backbone} + SpectralCNN(4-ch) + CrossAttention + SupCon")
        print(f"Total params:     {total / 1e6:.2f}M")
        print(f"Trainable (S1):   {trainable / 1e6:.2f}M\n")
        del model

    dispatch = {
        "train":           lambda: mode_train(args, device),
        "eval":            lambda: mode_eval(args, device),
        "gradcam":         lambda: mode_gradcam(args, device),
        "missed_deepfake": lambda: mode_missed_deepfake(args, device),
        "fft_analysis":    lambda: mode_fft_analysis(args),
    }
    dispatch[args.mode]()


if __name__ == "__main__":
    main()
