"""
Two-stage training pipeline.

Stage 1 — Classifier warm-up:
  EfficientNet backbone is frozen.  Only the frequency branch, fusion layer,
  and classifier are updated.  High LR (1e-3) is safe because random init
  weights in the new layers need a large step to reach a reasonable optimum
  quickly.  Avoids corrupting pretrained backbone features early in training.

Stage 2 — Fine-tuning:
  Last N blocks of EfficientNet are unfrozen.  LR drops to 1e-4 with cosine
  schedule.  This discriminative learning rate strategy lets the pretrained
  features adapt slowly to the target domain (AI-image detection) while the
  classifier leverages what Stage 1 learned.
"""

import time
import copy
import random
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast

from .config import cfg
from .model import DualBranchDetector, count_parameters
from .utils import AverageMeter, EarlyStopping, get_device, save_checkpoint, MetricTracker


# ---------------------------------------------------------------------------
# Focal Loss
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017) for binary/multi-class classification.

    FL(p_t) = -α_t · (1 − p_t)^γ · log(p_t)

    • γ (gamma): focusing parameter. γ=0 → standard CE. γ=2 is the standard
      choice; down-weights easy examples so the model focuses on hard ones.
    • α (alpha): class weighting for the positive (AI) class.
    • label_smoothing: propagated to the underlying CE computation.

    Works seamlessly as a drop-in replacement for CrossEntropyLoss,
    including with MixUp/CutMix (mixup_cutmix_criterion calls it twice).
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, targets, reduction="none",
            label_smoothing=self.label_smoothing,
        )                                                   # [B]
        pt = torch.exp(-ce)                                 # P(correct class) [B]
        focal_weight = (1.0 - pt) ** self.gamma            # [B]

        # Per-class alpha weights: index=class, deepfake gets higher weight
        # as minority class.  Falls back to binary behaviour for 2-class models.
        num_classes = logits.size(1)
        if num_classes == 2:
            alpha_t = torch.where(
                targets == 1,
                torch.full_like(pt, self.alpha),
                torch.full_like(pt, 1.0 - self.alpha),
            )
        else:
            # [real=1-a, ai=a, deepfake=a*1.5, ...]
            weights = [1.0 - self.alpha] + [self.alpha] * (num_classes - 1)
            weights[-1] = min(self.alpha * 1.5, 1.0)   # boost minority deepfake class
            w = torch.tensor(weights, device=logits.device, dtype=logits.dtype)
            alpha_t = w[targets]
        return (alpha_t * focal_weight * ce).mean()


# ---------------------------------------------------------------------------
# EMA (Exponential Moving Average) of model weights
# ---------------------------------------------------------------------------

class EMA:
    """
    Exponential Moving Average of model weights.
    shadow = decay * shadow + (1 - decay) * param
    Applied after each optimizer step.  At inference, EMA weights produce
    smoother, better-generalising predictions (~+0.5-1% accuracy for free).
    decay=0.9999 is standard; lower values (0.999) adapt faster on small data.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().float().clone()
                       for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            self.shadow[k] = self.decay * self.shadow[k] + (1.0 - self.decay) * v.float()

    def apply_shadow(self, model: nn.Module):
        """Load EMA weights into model (for evaluation / saving)."""
        dtype_map = {k: v.dtype for k, v in model.state_dict().items()}
        model.load_state_dict(
            {k: self.shadow[k].to(dtype_map[k]) for k in self.shadow}
        )

    def restore(self, model: nn.Module, original_state: dict):
        """Restore original (non-EMA) weights after evaluation."""
        model.load_state_dict(original_state)


# ---------------------------------------------------------------------------
# SAM (Sharpness Aware Minimization)
# ---------------------------------------------------------------------------

class SAM:
    """
    Sharpness Aware Minimization (Foret et al., 2021).

    Instead of minimising loss at w, SAM minimises the *worst-case* loss in a
    neighbourhood of radius ρ around w:

        min_w  max_{||ε||≤ρ} L(w + ε)

    Two-step update per batch:
      1. Perturb:  w̃ = w + ρ · ∇L(w) / ‖∇L(w)‖  (climb to sharpest neighbour)
      2. Restore+update: w ← w − η · ∇L(w̃)       (step away from the sharp valley)

    This finds flatter minima with better generalisation.  Applied only in
    Stage 2 (full fine-tune) where overfitting risk is highest.

    NOTE: SAM is used without AMP to avoid gradient-scale interactions with
    GradScaler.  The speed cost is ~1.8× vs AMP+SGD; float16 tensor cores
    are still used for the actual matmuls inside autocast contexts.
    """

    def __init__(self, base_optimizer: optim.Optimizer, rho: float = 0.05):
        self.base_optimizer = base_optimizer
        self.rho = rho
        # Expose param_groups so schedulers and state_dict work transparently
        self.param_groups = base_optimizer.param_groups
        self.defaults = base_optimizer.defaults
        self._old_params: dict = {}   # separate from base_optimizer.state

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False):
        """Compute ε = ρ·g/‖g‖ and perturb each param: w → w + ε."""
        grad_norm = self._grad_norm()
        scale = self.rho / (grad_norm + 1e-12)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                self._old_params[id(p)] = p.data.clone()  # don't pollute base_optimizer.state
                p.add_(p.grad * scale)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False):
        """Restore w from saved state, then apply base_optimizer update."""
        for group in self.param_groups:
            for p in group["params"]:
                if id(p) in self._old_params:
                    p.data = self._old_params.pop(id(p))
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def zero_grad(self, set_to_none: bool = True):
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return self.base_optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.base_optimizer.load_state_dict(state_dict)
        self.param_groups = self.base_optimizer.param_groups

    def _grad_norm(self) -> torch.Tensor:
        device = self.param_groups[0]["params"][0].device
        norms = [
            p.grad.norm(p=2).to(device)
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        return torch.norm(torch.stack(norms), p=2) if norms else torch.tensor(0.0, device=device)


# ---------------------------------------------------------------------------
# Supervised Contrastive Loss
# ---------------------------------------------------------------------------

class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al., 2020).

    For a batch of L2-normalised embeddings z ∈ R^{B×d} with labels y ∈ Z^B:
      - Positives: all pairs (i,j) where y_i == y_j, i ≠ j
      - Negatives: all pairs where y_i ≠ y_j
      L = -1/|P(i)| Σ_{p∈P(i)} log [ exp(z_i·z_p/τ) / Σ_{a≠i} exp(z_i·z_a/τ) ]

    temperature: τ (default 0.07). Smaller τ → sharper distribution.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        B = features.size(0)
        device = features.device

        # Similarity matrix [B, B], scaled
        sim = torch.matmul(features, features.T) / self.temperature   # [B,B]

        # Mask out self-similarity on diagonal
        mask_self = torch.eye(B, dtype=torch.bool, device=device)
        sim = sim.masked_fill(mask_self, -1e4)   # float16-safe (-1e9 overflows fp16)

        # Positive pairs: same label, different index
        labels = labels.unsqueeze(1)                                   # [B,1]
        pos_mask = (labels == labels.T) & ~mask_self                   # [B,B] bool

        # Log-softmax over all non-self pairs
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)     # [B,B]

        # Mean over positives for each anchor
        pos_count = pos_mask.sum(dim=1).float().clamp(min=1)           # [B]
        loss = -(log_prob * pos_mask).sum(dim=1) / pos_count           # [B]
        return loss.mean()


# ---------------------------------------------------------------------------
# MixUp & CutMix
# ---------------------------------------------------------------------------

def mixup_data(
    spatial: torch.Tensor,
    freq: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    B = spatial.size(0)
    idx = torch.randperm(B, device=spatial.device)

    mixed_spatial = lam * spatial + (1 - lam) * spatial[idx]
    mixed_freq = lam * freq + (1 - lam) * freq[idx]
    return mixed_spatial, mixed_freq, labels, labels[idx], lam


def cutmix_data(
    spatial: torch.Tensor,
    freq: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    B, _, H, W = spatial.shape
    idx = torch.randperm(B, device=spatial.device)

    # Box coordinates
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h, cut_w = int(H * cut_ratio), int(W * cut_ratio)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = max(0, cx - cut_w // 2)
    x2 = min(W, cx + cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    y2 = min(H, cy + cut_h // 2)

    spatial_mixed = spatial.clone()
    freq_mixed = freq.clone()
    spatial_mixed[:, :, y1:y2, x1:x2] = spatial[idx, :, y1:y2, x1:x2]

    # Adjust lambda to actual box area
    lam = 1.0 - (x2 - x1) * (y2 - y1) / (H * W)
    return spatial_mixed, freq_mixed, labels, labels[idx], lam


def mixup_cutmix_criterion(
    logits: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float,
    criterion: nn.Module,
) -> torch.Tensor:
    return lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def verify_setup(model: DualBranchDetector, optimizer: optim.Optimizer, stage: int) -> None:
    """
    Sanity-check model freeze state, LR groups, and loss config before training.
    Call once after build_optimizer(), before the epoch loop.
    """
    frozen    = [(n, p.shape) for n, p in model.named_parameters() if not p.requires_grad]
    trainable = [(n, p.shape) for n, p in model.named_parameters() if p.requires_grad]

    print(f"\n{'-'*60}")
    print(f"  verify_setup -- Stage {stage}")
    print(f"{'-'*60}")
    print(f"  Frozen    : {len(frozen):>4} tensors")
    print(f"  Trainable : {len(trainable):>4} tensors")

    # Spot-check: is EfficientNet backbone frozen in Stage 1?
    backbone_trainable = [n for n, _ in trainable if "spatial_branch.backbone" in n]
    freq_trainable     = [n for n, _ in trainable if "frequency_branch" in n]
    if stage == 1:
        if backbone_trainable:
            print(f"  [WARN] Stage 1: backbone has {len(backbone_trainable)} trainable params (expected 0)")
        else:
            print(f"  [OK]   Stage 1: backbone frozen")
        if freq_trainable:
            print(f"  [WARN] Stage 1: freq branch has {len(freq_trainable)} trainable params (expected 0)")
        else:
            print(f"  [OK]   Stage 1: freq branch frozen")
    else:
        print(f"  Stage 2: backbone trainable={len(backbone_trainable)}  freq trainable={len(freq_trainable)}")

    # LR groups
    base_opt = optimizer.base_optimizer if isinstance(optimizer, SAM) else optimizer
    print(f"\n  Optimizer param groups:")
    for i, g in enumerate(base_opt.param_groups):
        print(f"    group[{i}]: lr={g['lr']:.2e}  n_tensors={len(g['params'])}")

    # Loss config
    w1 = cfg.train.supcon_weight_stage1
    w2 = cfg.train.supcon_weight_stage2
    sw = w1 if stage == 1 else w2
    print(f"\n  Loss (Stage {stage}): {1-sw:.0%} CE + {sw:.0%} SupCon  "
          f"(temp={cfg.train.supcon_temperature})")
    print(f"  fusion_hidden_dim={cfg.model.fusion_hidden_dim}")
    print(f"{'-'*60}\n")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # benchmark=True: cuDNN picks fastest kernel for fixed 224×224 inputs.
    # deterministic left False (default) so benchmark gains are not cancelled.
    torch.backends.cudnn.benchmark = True


def build_optimizer(
    model: DualBranchDetector,
    lr: float,
    weight_decay: float,
    use_sam: bool = False,
    sam_rho: float = 0.05,
):
    backbone_params = list(model.spatial_branch.backbone.parameters())
    backbone_ids    = {id(p) for p in backbone_params}

    freq_params = list(model.frequency_branch.parameters())
    freq_ids    = {id(p) for p in freq_params}

    # fusion + classifier + proj_head — full LR
    other_params = [p for p in model.parameters()
                    if id(p) not in backbone_ids
                    and id(p) not in freq_ids
                    and p.requires_grad]

    # SpectralCNN — half LR (gradients are shallower than backbone)
    trainable_freq     = [p for p in freq_params     if p.requires_grad]
    # EfficientNet — tenth LR (preserve pretrained features)
    trainable_backbone = [p for p in backbone_params if p.requires_grad]

    param_groups = [{"params": other_params, "lr": lr}]
    if trainable_freq:
        param_groups.append({"params": trainable_freq, "lr": lr * 0.5})
    if trainable_backbone:
        param_groups.append({"params": trainable_backbone, "lr": lr * 0.1})

    adamw = optim.AdamW(param_groups, weight_decay=weight_decay)
    if use_sam:
        return SAM(adamw, rho=sam_rho)
    return adamw


def build_scheduler(optimizer: optim.Optimizer, num_epochs: int, warmup: int):
    def warmup_cosine(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, num_epochs - warmup)
        return 0.5 * (1 + np.cos(np.pi * progress))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_cosine)


# ---------------------------------------------------------------------------
# Single epoch
# ---------------------------------------------------------------------------

def _forward_loss(
    model, spatial, freq, labels, mixed_labels_b, lam,
    criterion, use_supcon, supcon_criterion, supcon_weight, is_train,
):
    """Single forward pass.

    Returns: (total_loss, ce_loss, supcon_loss, logits)
    ce_loss and supcon_loss are detached scalars for logging only.

    SupCon formulation: loss = (1 - w) * CE + w * SupCon
    """
    if use_supcon and is_train and mixed_labels_b is None:
        logits, proj = model.forward_with_proj(spatial, freq)
        ce_loss_t     = criterion(logits, labels)
        supcon_loss_t = supcon_criterion(proj, labels)
        loss = (1.0 - supcon_weight) * ce_loss_t + supcon_weight * supcon_loss_t
        return loss, ce_loss_t.detach().item(), supcon_loss_t.detach().item(), logits
    else:
        logits = model(spatial, freq)
        loss = (
            mixup_cutmix_criterion(logits, labels, mixed_labels_b, lam, criterion)
            if mixed_labels_b is not None else criterion(logits, labels)
        )
        return loss, loss.detach().item(), 0.0, logits


def run_epoch(
    model: DualBranchDetector,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[optim.Optimizer],
    device: torch.device,
    scaler: Optional[GradScaler],
    is_train: bool,
    use_mixup: bool = False,
    use_cutmix: bool = False,
    use_supcon: bool = False,
    supcon_criterion: Optional[nn.Module] = None,
    supcon_weight: float = 0.1,
    ema: Optional["EMA"] = None,
    use_sam: bool = False,
) -> Dict[str, float]:
    model.train(is_train)
    loss_meter    = AverageMeter()
    ce_meter      = AverageMeter()
    supcon_meter  = AverageMeter()
    correct = 0
    total   = 0
    _is_sam = is_train and use_sam and isinstance(optimizer, SAM)

    with torch.set_grad_enabled(is_train):
        for spatial, freq, labels in loader:
            spatial = spatial.to(device, non_blocking=True)
            freq    = freq.to(device, non_blocking=True)
            labels  = labels.to(device, non_blocking=True)

            mixed_labels_b, lam = None, 1.0
            if is_train:
                r = random.random()
                # Deepfake images already contain face-blending artifacts.
                # Applying MixUp/CutMix on top creates ambiguous signals
                # ("deepfake or augmentation?"). Scale down aug probability
                # to 10% for any batch that contains deepfake samples.
                _df_label = cfg.data.class_to_idx.get("deepfake", 2)
                has_deepfake = (labels == _df_label).any().item()
                aug_scale = 0.1 if has_deepfake else 1.0

                if use_cutmix and r < cfg.aug.cutmix_prob * aug_scale:
                    spatial, freq, labels, mixed_labels_b, lam = cutmix_data(
                        spatial, freq, labels, cfg.aug.cutmix_alpha
                    )
                elif use_mixup and r < (cfg.aug.mixup_prob + cfg.aug.cutmix_prob) * aug_scale:
                    spatial, freq, labels, mixed_labels_b, lam = mixup_data(
                        spatial, freq, labels, cfg.aug.mixup_alpha
                    )

            if _is_sam:
                optimizer.zero_grad()
                loss, ce_v, sc_v, logits = _forward_loss(
                    model, spatial, freq, labels, mixed_labels_b, lam,
                    criterion, use_supcon, supcon_criterion, supcon_weight, is_train,
                )
                loss.backward()
                optimizer.first_step(zero_grad=True)
                loss, ce_v, sc_v, logits = _forward_loss(
                    model, spatial, freq, labels, mixed_labels_b, lam,
                    criterion, use_supcon, supcon_criterion, supcon_weight, is_train,
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.second_step(zero_grad=True)
            else:
                with autocast("cuda", enabled=scaler is not None):
                    loss, ce_v, sc_v, logits = _forward_loss(
                        model, spatial, freq, labels, mixed_labels_b, lam,
                        criterion, use_supcon, supcon_criterion, supcon_weight, is_train,
                    )

                if is_train:
                    optimizer.zero_grad()
                    if scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()

            if is_train and ema is not None:
                ema.update(model)

            B = spatial.size(0)
            loss_meter.update(loss.item(), B)
            ce_meter.update(ce_v, B)
            supcon_meter.update(sc_v, B)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += B

    acc = correct / total if total > 0 else 0.0
    return {
        "loss":       loss_meter.avg,
        "accuracy":   acc,
        "ce_loss":    ce_meter.avg,
        "supcon_loss": supcon_meter.avg,
    }


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_prefix_recall(
    model: DualBranchDetector,
    val_dataset,
    target_families: List[str],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, float]:
    """
    Compute per-family recall on the validation set.
    Uses GPU batching — typically <5s for 1000 images on RTX 3060.
    """
    from PIL import Image as _PIL
    model.eval()
    stats: Dict[str, List] = {f: [0, 0] for f in target_families}

    # Collect only target-family items upfront
    items = [
        (img_path, label, family)
        for (img_path, label), family in zip(val_dataset.samples, val_dataset.families)
        if family in target_families
    ]
    if not items:
        return {f: float("nan") for f in target_families}

    size = val_dataset.size
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        spatials, freqs, labels_b, fams_b = [], [], [], []
        for img_path, label, fam in chunk:
            try:
                pil    = _PIL.open(img_path).convert("RGB")
                img_np = np.array(pil.resize((size, size)))
                spatials.append(val_dataset._to_tensor_norm(pil.resize((size, size))))
                freqs.append(val_dataset._fft_from_numpy(img_np))
                labels_b.append(label)
                fams_b.append(fam)
            except Exception:
                pass
        if not spatials:
            continue
        s     = torch.stack(spatials).to(device)
        f     = torch.stack(freqs).to(device)
        preds = model(s, f).argmax(dim=1).cpu().tolist()
        for pred, label, fam in zip(preds, labels_b, fams_b):
            stats[fam][1] += 1
            if pred == label:
                stats[fam][0] += 1

    return {fam: (v[0] / v[1] if v[1] > 0 else float("nan")) for fam, v in stats.items()}


def train_stage(
    model: DualBranchDetector,
    train_loader: DataLoader,
    val_loader: DataLoader,
    stage: int,
    device: torch.device,
    tracker: MetricTracker,
) -> DualBranchDetector:
    """Generic stage training loop with early stopping and auto-resume."""

    if stage == 1:
        lr = cfg.train.stage1_lr
        wd = cfg.train.stage1_weight_decay
        epochs = cfg.train.stage1_epochs
        use_aug = False    # MixUp/CutMix only in Stage 2 once backbone is warm
        use_supcon = True  # SupCon active from Stage 1 (70% CE + 30% SupCon)
        supcon_weight_val = cfg.train.supcon_weight_stage1
        # Freeze SpectralCNN alongside EfficientNet — both frozen in Stage 1
        # so CrossAttention gradients flow symmetrically in Stage 2.
        model.freeze_freq_branch()
    else:
        lr = cfg.train.stage2_lr
        wd = cfg.train.stage2_weight_decay
        epochs = cfg.train.stage2_epochs
        use_aug = True
        use_supcon = True
        supcon_weight_val = cfg.train.supcon_weight_stage2  # 50% CE + 50% SupCon
        model.unfreeze_for_stage2()  # unfreeze backbone last blocks + freq branch

    total_p, trainable_p = count_parameters(model)
    print(f"\n{'='*60}")
    print(f"  Stage {stage} Training")
    print(f"  Total params:     {total_p/1e6:.2f}M")
    print(f"  Trainable params: {trainable_p/1e6:.2f}M")
    print(f"  LR: {lr}  |  Epochs: {epochs}")
    print(f"{'='*60}\n")

    _use_sam = (stage == 2) and cfg.train.use_sam
    optimizer = build_optimizer(model, lr, wd, use_sam=_use_sam, sam_rho=cfg.train.sam_rho)
    verify_setup(model, optimizer, stage)
    if _use_sam:
        print(f"  [SAM] rho={cfg.train.sam_rho}  (2× forward passes per batch, no AMP)")
    sched_opt = optimizer.base_optimizer if _use_sam else optimizer
    scheduler = build_scheduler(sched_opt, epochs, cfg.train.warmup_epochs)
    ema = EMA(model, decay=0.9999) if stage == 2 else None
    criterion = FocalLoss(
        gamma=cfg.train.focal_gamma,
        alpha=cfg.train.focal_alpha,
        label_smoothing=cfg.train.label_smoothing,
    )
    supcon_criterion = SupConLoss(temperature=cfg.train.supcon_temperature)
    # Stage 1: aggressive early stop — head-only, overfits fast
    # Stage 2: patient early stop — backbone adapts slowly
    es_patience  = (cfg.train.stage1_early_stopping_patience
                    if stage == 1 else cfg.train.early_stopping_patience)
    es_min_delta = (cfg.train.stage1_early_stopping_min_delta
                    if stage == 1 else cfg.train.early_stopping_min_delta)
    early_stop = EarlyStopping(patience=es_patience, min_delta=es_min_delta)
    print(f"  Early stop: patience={es_patience}  min_delta={es_min_delta}")
    scaler = GradScaler("cuda") if device.type == "cuda" else None

    best_val_loss = float("inf")
    best_state = None
    start_epoch = 1
    resume_path = Path(cfg.train.checkpoint_dir) / f"latest_stage{stage}.pth"

    # Auto-resume: load latest epoch checkpoint if it exists
    if resume_path.exists():
        try:
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            if scaler and "scaler" in ckpt:
                scaler.load_state_dict(ckpt["scaler"])
            start_epoch = ckpt["epoch"] + 1
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
            early_stop.counter = ckpt.get("early_stop_counter", 0)
            early_stop.best_loss = ckpt.get("early_stop_best_loss", float("inf"))
            print(f"[Resume] Stage {stage} epoch {ckpt['epoch']} checkpoint yuklendi, epoch {start_epoch}'den devam.")
        except Exception as e:
            print(f"[Resume] Checkpoint yuklenemedi ({e}), bastan basliyor.")
            start_epoch = 1

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()

        train_metrics = run_epoch(
            model, train_loader, criterion, optimizer, device, scaler,
            is_train=True, use_mixup=use_aug, use_cutmix=use_aug,
            use_supcon=use_supcon, supcon_criterion=supcon_criterion,
            supcon_weight=supcon_weight_val, ema=ema, use_sam=_use_sam,
        )
        # Evaluate with EMA weights if available
        if ema is not None:
            _orig = copy.deepcopy(model.state_dict())
            ema.apply_shadow(model)
            val_metrics = run_epoch(model, val_loader, criterion, None, device, None, is_train=False)
            ema.restore(model, _orig)
        else:
            val_metrics = run_epoch(model, val_loader, criterion, None, device, None, is_train=False)

        scheduler.step()
        elapsed = time.time() - t0

        # Per-prefix recall for two sentinel families
        _val_ds = val_loader.dataset
        prefix_recall = compute_prefix_recall(
            model, _val_ds,
            target_families=["openrl_df", "camera_real"],
            device=device,
        )
        orl_r  = prefix_recall.get("openrl_df",   float("nan"))
        cam_r  = prefix_recall.get("camera_real",  float("nan"))

        print(
            f"[Stage {stage}] Epoch {epoch:02d}/{epochs} | "
            f"Loss: {train_metrics['loss']:.4f} (CE:{train_metrics['ce_loss']:.3f}"
            f" SC:{train_metrics['supcon_loss']:.3f}) | "
            f"Tr Acc: {train_metrics['accuracy']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f}  Val Acc: {val_metrics['accuracy']:.4f} | "
            f"openrl={orl_r:.3f} cam={cam_r:.3f} | "
            f"LR: {scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s"
        )

        # Store prefix recalls in val_metrics for tracker
        val_metrics["openrl_recall"]      = orl_r
        val_metrics["camera_real_recall"] = cam_r
        tracker.update(stage, epoch, train_metrics, val_metrics)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())
            save_checkpoint(model, optimizer, epoch, val_metrics, stage)

        # Save resume checkpoint every epoch (overwrites previous)
        resume_ckpt = {
            "epoch": epoch,
            "stage": stage,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "metrics": val_metrics,
            "best_val_loss": best_val_loss,
            "early_stop_counter": early_stop.counter,
            "early_stop_best_loss": early_stop.best_loss,
        }
        if scaler:
            resume_ckpt["scaler"] = scaler.state_dict()
        torch.save(resume_ckpt, resume_path)

        if early_stop(val_metrics["loss"]):
            print(f"  Early stopping triggered at epoch {epoch}.")
            break

    # Stage complete — remove resume checkpoint
    if resume_path.exists():
        resume_path.unlink()

    if best_state is not None:
        model.load_state_dict(best_state)

    # Apply EMA weights to final model (Stage 2 only)
    if ema is not None:
        print("  [EMA] Son model EMA agirliklariyla guncellendi.")
        ema.apply_shadow(model)

    return model


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def train(
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: Optional[torch.device] = None,
    start_stage: int = 1,
) -> Tuple[DualBranchDetector, MetricTracker]:
    """
    start_stage=1 : full pipeline (Stage 1 → Stage 2)
    start_stage=2 : load best_model_stage1.pth and run only Stage 2
    """
    if device is None:
        device = get_device()

    set_seed(cfg.train.seed)

    from .utils import load_checkpoint

    if start_stage == 2:
        # Resume: load Stage 1 best weights, skip to Stage 2
        stage1_path = Path(cfg.train.checkpoint_dir) / "best_model_stage1.pth"
        fallback    = Path(cfg.train.checkpoint_dir) / cfg.train.best_model_name
        ckpt_path   = stage1_path if stage1_path.exists() else fallback
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Stage 1 checkpoint bulunamadi: {ckpt_path}\n"
                "Once Stage 1'i tamamlayin: python main.py --mode train --stage 1"
            )
        model = DualBranchDetector(freeze_backbone=False).to(device)
        load_checkpoint(model, str(ckpt_path), device)
        print(f"[Resume] Stage 1 checkpoint yuklendi: {ckpt_path}")
    else:
        model = DualBranchDetector(freeze_backbone=True).to(device)

    # torch.compile: JIT-compiles the model for ~20-30% faster iterations.
    # Requires Triton, which is NOT available on Windows — skip on win32.
    import sys as _sys
    if device.type == "cuda" and hasattr(torch, "compile") and _sys.platform != "win32":
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("[torch.compile] Model compiled — first epoch will be slower (JIT warmup).")
        except Exception as e:
            print(f"[torch.compile] Skipped: {e}")
    else:
        if _sys.platform == "win32":
            print("[torch.compile] Skipped — Triton not supported on Windows.")

    tracker = MetricTracker()

    if start_stage <= 1:
        model = train_stage(model, train_loader, val_loader, stage=1, device=device, tracker=tracker)

    model = train_stage(model, train_loader, val_loader, stage=2, device=device, tracker=tracker)

    print("\n  Training complete.")
    return model, tracker
