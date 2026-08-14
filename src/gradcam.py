"""
Gradient-weighted Class Activation Mapping (Grad-CAM) for both branches.

Grad-CAM (Selvaraju et al., 2017):
  1. Forward-pass → record target layer activations A^k (HxW).
  2. Backpropagate class score y^c → gradients ∂y^c/∂A^k.
  3. Global-avg-pool gradients → importance weights α^k_c.
  4. Weighted activation sum with ReLU → saliency map.
  5. Upsample to input resolution.

For missed-deepfake diagnosis we run Grad-CAM twice on each image:
  • w.r.t. deepfake class  → "where should the model look?"
  • w.r.t. real class      → "what confused it into predicting real?"

Cross-attention alpha (stored in model.fusion.last_alpha after each
forward pass) quantifies how much the frequency branch is weighted vs.
the spatial branch.  Low alpha on missed deepfakes would indicate that
the frequency artifacts are being suppressed by attention gating.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from typing import Optional, Tuple, List, Dict
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .config import cfg
from .dataset import get_spatial_transforms, FFTTransform


# ---------------------------------------------------------------------------
# Hook-based Grad-CAM
# ---------------------------------------------------------------------------

class GradCAM:
    """
    Generic Grad-CAM that attaches to any Conv-based layer via forward/backward hooks.

    Usage:
        gcam = GradCAM(model, target_layer=model.spatial_branch.backbone.blocks[-1])
        heatmap = gcam(spatial_input, freq_input, class_idx=2)  # 2 = deepfake
        gcam.remove_hooks()
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._register_hooks()

    def _register_hooks(self):
        def fwd_hook(module, input, output):
            self._activations = output.detach()

        def bwd_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._fwd_handle = self.target_layer.register_forward_hook(fwd_hook)
        self._bwd_handle = self.target_layer.register_full_backward_hook(bwd_hook)

    def remove_hooks(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __call__(
        self,
        spatial_input: torch.Tensor,   # [1, 3, H, W]
        freq_input: torch.Tensor,       # [1, 40, H, W]
        class_idx: int,
    ) -> np.ndarray:
        """Returns a saliency map in [0,1] of shape (H, W)."""
        self.model.eval()
        spatial_input = spatial_input.requires_grad_(True)
        freq_input = freq_input.requires_grad_(True)

        logits = self.model(spatial_input, freq_input)
        self.model.zero_grad()
        logits[0, class_idx].backward()

        # α^k = (1/Z) ΣΣ ∂y^c/∂A^k
        alpha = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (alpha * self.activations).sum(dim=1).squeeze(0)
        cam = F.relu(cam)

        cam_np = cam.detach().cpu().numpy()
        if cam_np.max() > 1e-8:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        return cam_np

    @property
    def activations(self) -> torch.Tensor:
        if self._activations is None:
            raise RuntimeError("No activations — run a forward pass first.")
        return self._activations

    @property
    def gradients(self) -> torch.Tensor:
        if self._gradients is None:
            raise RuntimeError("No gradients — run a backward pass first.")
        return self._gradients


# ---------------------------------------------------------------------------
# Branch-specific target layers
# ---------------------------------------------------------------------------

def get_spatial_target_layer(model: nn.Module) -> nn.Module:
    """Last convolutional block of EfficientNet-B3 (blocks[-1])."""
    return model.spatial_branch.backbone.blocks[-1]


def get_frequency_target_layer(model: nn.Module) -> nn.Module:
    """
    Last SpectralCNNBlock before SEBlock and final MaxPool.

    features layout:
      [0] SpectralCNNBlock(40→32)   [1] MaxPool
      [2] SpectralCNNBlock(32→64)   [3] MaxPool
      [4] SpectralCNNBlock(64→128)  [5] MaxPool
      [6] SpectralCNNBlock(128→256) [7] MaxPool  [8] SEBlock

    Index 6 is the deepest conv block — correct Grad-CAM target.
    """
    return model.frequency_branch.features[6]


# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------

def overlay_heatmap(
    base_img: np.ndarray,   # HxW or HxWx3, float [0,1] or uint8
    heatmap: np.ndarray,    # HxW float [0,1]
    alpha: float = 0.45,
    colormap: str = "jet",
) -> np.ndarray:
    """Blend heatmap onto base image. Returns HxWx3 uint8."""
    if base_img.ndim == 2:
        base_img = np.stack([base_img] * 3, axis=2)
    if base_img.dtype != np.uint8:
        base_img = (np.clip(base_img, 0, 1) * 255).astype(np.uint8)
    H, W = base_img.shape[:2]
    heatmap_resized = np.array(
        Image.fromarray((heatmap * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    ) / 255.0
    cmap = cm.get_cmap(colormap)
    heatmap_rgb = (cmap(heatmap_resized)[:, :, :3] * 255).astype(np.uint8)
    return (alpha * heatmap_rgb + (1 - alpha) * base_img).astype(np.uint8)


def denormalise_spatial(tensor: torch.Tensor) -> np.ndarray:
    """Undo ImageNet normalisation → HxWx3 float [0,1]."""
    mean = np.array(cfg.data.mean)
    std = np.array(cfg.data.std)
    img = tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    return np.clip(img * std + mean, 0, 1)


def fft_channel_to_display(tensor: torch.Tensor) -> np.ndarray:
    """
    Extract ch0 (FFT log-magnitude) from 40-ch freq tensor → HxW float [0,1].
    Ch0 was normalised as (x - 0.5) / 0.5 in FFTTransform; undo it here.
    """
    arr = tensor.squeeze(0)[0].detach().cpu().numpy()
    arr = arr * 0.5 + 0.5   # undo (x-0.5)/0.5
    return np.clip(arr, 0, 1)


# ---------------------------------------------------------------------------
# Core dual-branch Grad-CAM helper
# ---------------------------------------------------------------------------

def _compute_dual_gradcam(
    model: nn.Module,
    spatial_tensor: torch.Tensor,
    freq_tensor: torch.Tensor,
    class_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute spatial and frequency Grad-CAM heatmaps for a single class.
    Hooks are registered, used, and removed within this call.

    Returns: (spatial_heatmap [H,W], freq_heatmap [H,W])
    """
    sp_layer = get_spatial_target_layer(model)
    gcam_sp = GradCAM(model, target_layer=sp_layer)
    heatmap_sp = gcam_sp(spatial_tensor, freq_tensor, class_idx)
    gcam_sp.remove_hooks()

    fr_layer = get_frequency_target_layer(model)
    gcam_fr = GradCAM(model, target_layer=fr_layer)
    heatmap_fr = gcam_fr(spatial_tensor, freq_tensor, class_idx)
    gcam_fr.remove_hooks()

    return heatmap_sp, heatmap_fr


# ---------------------------------------------------------------------------
# Standard 4-panel Grad-CAM visualisation
# ---------------------------------------------------------------------------

def visualise_gradcam(
    model: nn.Module,
    spatial_tensor: torch.Tensor,
    freq_tensor: torch.Tensor,
    true_label: int,
    save_path: Optional[str] = None,
    class_idx: Optional[int] = None,
    device: Optional[torch.device] = None,
):
    """
    4-panel figure: [Original] [Spatial Grad-CAM] [FFT] [Freq Grad-CAM].
    class_idx: which class to compute gradients for (defaults to true_label).
    """
    if device is None:
        device = torch.device("cpu")
    if class_idx is None:
        class_idx = true_label

    spatial_tensor = spatial_tensor.to(device)
    freq_tensor = freq_tensor.to(device)

    heatmap_sp, heatmap_fr = _compute_dual_gradcam(
        model, spatial_tensor, freq_tensor, class_idx
    )

    with torch.no_grad():
        logits = model(spatial_tensor, freq_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(logits.argmax(dim=1).item())

    class_names = cfg.data.classes
    pred_name = class_names[pred_idx]
    true_name = class_names[true_label]
    cam_name = class_names[class_idx]
    correct = "✓" if pred_idx == true_label else "✗"

    spatial_np = denormalise_spatial(spatial_tensor.cpu())
    fft_np = fft_channel_to_display(freq_tensor.cpu())

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    titles = [
        "Original Image",
        f"Spatial Grad-CAM\n(↑ {cam_name})",
        "FFT Magnitude (ch0)",
        f"Freq Grad-CAM\n(↑ {cam_name})",
    ]
    imgs = [
        (spatial_np * 255).astype(np.uint8),
        overlay_heatmap(spatial_np, heatmap_sp),
        (fft_np * 255).astype(np.uint8),
        overlay_heatmap(np.stack([fft_np] * 3, axis=2), heatmap_fr),
    ]
    cmaps = [None, None, "magma", None]

    for ax, img, title, cmap in zip(axes, imgs, titles, cmaps):
        if cmap:
            ax.imshow(img, cmap=cmap)
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    prob_str = "  ".join(
        f"P({class_names[i]})={probs[i]:.3f}" for i in range(len(probs))
    )
    fig.suptitle(
        f"True: {true_name}  |  Pred: {pred_name} {correct}  |  {prob_str}",
        fontsize=12, fontweight="bold", y=1.02,
    )

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Saved] {save_path}")
    plt.close()
    return heatmap_sp, heatmap_fr


# ---------------------------------------------------------------------------
# Missed-deepfake 6-panel diagnostic
# ---------------------------------------------------------------------------

def visualise_missed_deepfake(
    model: nn.Module,
    spatial_tensor: torch.Tensor,
    freq_tensor: torch.Tensor,
    save_path: Optional[str] = None,
    device: Optional[torch.device] = None,
):
    """
    6-panel diagnostic for a deepfake misclassified as real.

    Layout:
      [Original]           [Spatial → deepfake]  [Freq → deepfake]
      [FFT Magnitude]      [Spatial → real]       [Freq → real]

    Top row: what activation the deepfake class produces (model's "deepfake radar").
    Bottom row: why the model is confident it's "real" — what cues trigger real class.
    The FFT panel replaces the bottom-left slot to keep the spectrum visible.
    """
    if device is None:
        device = torch.device("cpu")

    spatial_tensor = spatial_tensor.to(device)
    freq_tensor = freq_tensor.to(device)

    DF_IDX   = cfg.data.class_to_idx["deepfake"]
    REAL_IDX = cfg.data.class_to_idx["real"]

    hs_df, hf_df = _compute_dual_gradcam(model, spatial_tensor, freq_tensor, DF_IDX)
    hs_re, hf_re = _compute_dual_gradcam(model, spatial_tensor, freq_tensor, REAL_IDX)

    with torch.no_grad():
        logits = model(spatial_tensor, freq_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    alpha_val = getattr(model.fusion, "last_alpha", None)

    spatial_np = denormalise_spatial(spatial_tensor.cpu())
    fft_np = fft_channel_to_display(freq_tensor.cpu())

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # row 0 → deepfake-class activations
    axes[0, 0].imshow((spatial_np * 255).astype(np.uint8))
    axes[0, 0].set_title("Original Image", fontsize=11)
    axes[0, 1].imshow(overlay_heatmap(spatial_np, hs_df))
    axes[0, 1].set_title("Spatial → deepfake class\n(what should catch it)", fontsize=11)
    axes[0, 2].imshow(overlay_heatmap(np.stack([fft_np] * 3, axis=2), hf_df))
    axes[0, 2].set_title("Freq → deepfake class\n(spectral artifacts for detection)", fontsize=11)

    # row 1 → real-class activations + FFT reference
    axes[1, 0].imshow((fft_np * 255).astype(np.uint8), cmap="magma")
    axes[1, 0].set_title("FFT Magnitude (ch0)\n(spectral reference)", fontsize=11)
    axes[1, 1].imshow(overlay_heatmap(spatial_np, hs_re))
    axes[1, 1].set_title("Spatial → real class\n(why it thinks real)", fontsize=11)
    axes[1, 2].imshow(overlay_heatmap(np.stack([fft_np] * 3, axis=2), hf_re))
    axes[1, 2].set_title("Freq → real class\n(spectral cues for real)", fontsize=11)

    for ax in axes.flat:
        ax.axis("off")

    class_names = cfg.data.classes
    prob_str = "  ".join(f"P({class_names[i]})={probs[i]:.3f}" for i in range(len(probs)))
    alpha_str = f"  |  Cross-Attn α={alpha_val:.3f}" if alpha_val is not None else ""

    fig.suptitle(
        f"MISSED DEEPFAKE  |  {prob_str}{alpha_str}",
        fontsize=13, fontweight="bold", color="crimson",
    )

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Saved] {save_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Aggregate alpha comparison: TP vs FN deepfakes
# ---------------------------------------------------------------------------

def _collect_deepfake_alpha(
    model: nn.Module,
    loader,
    device: torch.device,
    max_samples: int = 200,
) -> Tuple[List[float], List[float]]:
    """
    Run inference on all deepfake samples and collect cross-attention alpha.
    Returns (alpha_tp, alpha_fn): alpha values for correctly/incorrectly classified deepfakes.
    """
    model.eval()
    DF_IDX   = cfg.data.class_to_idx["deepfake"]
    REAL_IDX = cfg.data.class_to_idx["real"]
    alpha_tp, alpha_fn = [], []
    count = 0

    for spatial, freq, labels in loader:
        B = spatial.size(0)
        for i in range(B):
            if count >= max_samples:
                return alpha_tp, alpha_fn
            if labels[i].item() != DF_IDX:
                continue
            s = spatial[i:i+1].to(device)
            f = freq[i:i+1].to(device)
            with torch.no_grad():
                logits = model(s, f)
                pred = int(logits.argmax(dim=1).item())
            a = getattr(model.fusion, "last_alpha", None)
            if a is None:
                continue
            if pred == DF_IDX:
                alpha_tp.append(float(a))
            else:
                alpha_fn.append(float(a))
            count += 1

    return alpha_tp, alpha_fn


def plot_alpha_comparison(
    alpha_tp: List[float],
    alpha_fn: List[float],
    save_path: str = "outputs/gradcam_missed_deepfake/alpha_comparison.png",
):
    """
    Histogram comparing cross-attention alpha distribution for
    correctly detected (TP) vs missed (FN) deepfakes.

    Low alpha means the spatial branch dominates.
    If FN deepfakes have systematically lower alpha, the frequency branch
    is being suppressed precisely when it should compensate (e.g., wide-angle
    full-body shots where facial artifacts are absent).
    """
    if not alpha_tp and not alpha_fn:
        print("[INFO] No alpha values to plot — model.fusion.last_alpha not set.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, 1, 30)

    if alpha_tp:
        ax.hist(alpha_tp, bins=bins, alpha=0.6, color="steelblue",
                label=f"TP deepfake (n={len(alpha_tp)}, μ={np.mean(alpha_tp):.3f})")
    if alpha_fn:
        ax.hist(alpha_fn, bins=bins, alpha=0.6, color="crimson",
                label=f"FN deepfake / missed (n={len(alpha_fn)}, μ={np.mean(alpha_fn):.3f})")

    ax.set_xlabel("Cross-attention α (spatial branch weight)")
    ax.set_ylabel("Count")
    ax.set_title("Cross-attention α: Correctly Detected vs Missed Deepfakes\n"
                 "(Low α → spatial branch dominates; High α → frequency branch suppressed)")
    ax.legend()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {save_path}")


# ---------------------------------------------------------------------------
# Batch analyses — main entry points
# ---------------------------------------------------------------------------

def run_missed_deepfake_analysis(
    model: nn.Module,
    loader,
    device: torch.device,
    n_samples: int = 16,
    save_dir: str = "outputs/gradcam_missed_deepfake",
    max_alpha_samples: int = 300,
) -> Dict:
    """
    1. Collect cross-attention alpha for all deepfakes (TP + FN) → plot histogram.
    2. For FN deepfakes (deepfake predicted as real) → 6-panel Grad-CAM diagnostic.

    Returns aggregate statistics dict.
    """
    save_dir_path = Path(save_dir)
    save_dir_path.mkdir(parents=True, exist_ok=True)

    # --- Phase 1: alpha distribution ---
    print("[Grad-CAM] Collecting cross-attention alpha for deepfake samples ...")
    alpha_tp, alpha_fn = _collect_deepfake_alpha(model, loader, device, max_samples=max_alpha_samples)
    plot_alpha_comparison(
        alpha_tp, alpha_fn,
        save_path=str(save_dir_path / "alpha_comparison.png"),
    )

    # --- Phase 2: 6-panel visualisation for FN deepfakes ---
    print(f"[Grad-CAM] Visualising up to {n_samples} missed deepfakes ...")
    model.eval()
    DF_IDX   = cfg.data.class_to_idx["deepfake"]
    REAL_IDX = cfg.data.class_to_idx["real"]
    class_names = cfg.data.classes

    stats: Dict[str, List] = defaultdict(list)
    found = 0

    for spatial, freq, labels in loader:
        if found >= n_samples:
            break
        B = spatial.size(0)
        for i in range(B):
            if found >= n_samples:
                break
            if labels[i].item() != DF_IDX:
                continue

            s = spatial[i:i+1].to(device)
            f = freq[i:i+1].to(device)

            with torch.no_grad():
                logits = model(s, f)
                probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]
                pred   = int(logits.argmax(dim=1).item())

            if pred != REAL_IDX:
                continue   # only care about deepfake→real FN

            p_df = float(probs[DF_IDX])
            p_re = float(probs[REAL_IDX])
            stats["p_deepfake"].append(p_df)
            stats["p_real"].append(p_re)
            alpha_val = getattr(model.fusion, "last_alpha", None)
            if alpha_val is not None:
                stats["alpha"].append(float(alpha_val))

            fname = f"missed_{found:04d}_pReal{p_re:.2f}_pDF{p_df:.2f}.png"
            save_path = str(save_dir_path / fname)

            try:
                visualise_missed_deepfake(
                    model=model,
                    spatial_tensor=s,
                    freq_tensor=f,
                    save_path=save_path,
                    device=device,
                )
            except Exception as e:
                print(f"[WARN] Grad-CAM failed for missed-df #{found}: {e}")

            found += 1

    if found == 0:
        print("[INFO] No missed deepfakes (deepfake→real) found in this loader.")
    else:
        print(f"\n[Missed Deepfake Stats] n_visualised={found}")

    agg: Dict = {}
    for k, vals in stats.items():
        if vals:
            agg[k + "_mean"] = float(np.mean(vals))
            agg[k + "_std"]  = float(np.std(vals))
            print(f"  {k}: mean={agg[k+'_mean']:.4f}  std={agg[k+'_std']:.4f}")

    if alpha_tp or alpha_fn:
        agg["alpha_tp_mean"] = float(np.mean(alpha_tp)) if alpha_tp else float("nan")
        agg["alpha_fn_mean"] = float(np.mean(alpha_fn)) if alpha_fn else float("nan")
        diff = agg["alpha_fn_mean"] - agg["alpha_tp_mean"]
        print(f"\n  alpha TP={agg['alpha_tp_mean']:.4f}  FN={agg['alpha_fn_mean']:.4f}  "
              f"Δ={diff:+.4f} ({'freq branch more suppressed on FN' if diff > 0 else 'freq branch active on FN'})")

    return agg


def run_gradcam_analysis(
    model: nn.Module,
    loader,
    device: torch.device,
    n_samples: int = 8,
    save_dir: str = cfg.gradcam_dir,
):
    """
    General Grad-CAM batch: visualise n_samples from the loader.
    Grad-CAM is computed w.r.t. the true class for each sample.
    Includes a mix of correct and incorrect predictions.
    """
    save_dir_path = Path(save_dir)
    save_dir_path.mkdir(parents=True, exist_ok=True)

    model.eval()
    sample_count = 0
    class_names = cfg.data.classes

    for spatial, freq, labels in loader:
        B = spatial.size(0)
        for i in range(B):
            if sample_count >= n_samples:
                return

            s = spatial[i:i+1].to(device)
            f = freq[i:i+1].to(device)
            true_label = int(labels[i].item())

            with torch.no_grad():
                logits = model(s, f)
                pred = int(logits.argmax(dim=1).item())

            status     = "correct" if pred == true_label else "wrong"
            class_name = class_names[true_label]
            save_path  = str(
                save_dir_path / f"sample_{sample_count:04d}_{class_name}_{status}.png"
            )

            try:
                visualise_gradcam(
                    model=model,
                    spatial_tensor=s,
                    freq_tensor=f,
                    true_label=true_label,
                    save_path=save_path,
                    class_idx=true_label,
                    device=device,
                )
            except Exception as e:
                print(f"[WARN] Grad-CAM failed for sample {sample_count}: {e}")

            sample_count += 1
