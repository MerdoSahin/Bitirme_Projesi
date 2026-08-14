"""
Central configuration for the AI Image Detection system.
All hyperparameters and paths are defined here for reproducibility.
"""
import os
from dataclasses import dataclass, field
from typing import Tuple, List

@dataclass
class DataConfig:
    data_root: str = "data/processed"
    image_size: int = 224
    num_workers: int = 2        # spawn context on Windows
    pin_memory: bool = True

    # Split ratios: 70% train, 15% val, 15% test
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Normalization constants (ImageNet statistics for spatial branch)
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406)
    std: Tuple[float, ...] = (0.229, 0.224, 0.225)

    # Class labels  (0=real, 1=ai, 2=deepfake)
    classes: List[str] = field(default_factory=lambda: ["real", "ai", "deepfake"])
    class_to_idx: dict = field(default_factory=lambda: {"real": 0, "ai": 1, "deepfake": 2})


@dataclass
class ModelConfig:
    # Spatial branch
    backbone: str = "efficientnet_b3"   # timm model name
    backbone_pretrained: bool = True
    spatial_feature_dim: int = 1536     # EfficientNet-B3 output

    # Frequency branch  (1 FFT + 30 SRM + 2 DCT + 2 LBP + 4 Gabor + 1 Noise = 40 channels)
    freq_in_channels: int = 40           # 1 FFT + 30 SRM + 2 DCT + 2 LBP + 4 Gabor + 1 Noise
    freq_feature_dim: int = 256         # custom CNN output

    # Fusion
    fusion_hidden_dim: int = 512
    fusion_dropout: float = 0.5
    classifier_hidden_dim: int = 128
    classifier_dropout: float = 0.3
    num_classes: int = 3

    # Projection head (Supervised Contrastive Learning)
    proj_dim: int = 128


@dataclass
class TrainConfig:
    # General
    seed: int = 42
    device: str = "cuda"    # fallback to cpu handled in utils

    # Batch sizes
    stage1_batch_size: int = 32
    stage2_batch_size: int = 16

    # Stage 1: backbone frozen, train classifier only
    stage1_epochs: int = 15
    stage1_lr: float = 1e-3
    stage1_weight_decay: float = 1e-4

    # Stage 2: fine-tune last N backbone layers + classifier
    stage2_epochs: int = 25
    stage2_lr: float = 1e-4
    stage2_weight_decay: float = 1e-4
    unfreeze_last_n_blocks: int = 3     # unfreeze last 3 blocks of EfficientNet

    # Scheduler
    scheduler: str = "cosine"           # "cosine" | "step"
    warmup_epochs: int = 3

    # Early stopping — Stage 1 (head-only, overfits fast)
    stage1_early_stopping_patience: int  = 5
    stage1_early_stopping_min_delta: float = 0.002
    # Early stopping — Stage 2 (backbone adapts slowly)
    early_stopping_patience: int = 8
    early_stopping_min_delta: float = 1e-4

    # Loss
    label_smoothing: float = 0.1
    focal_gamma: float = 2.0            # Focal Loss focusing parameter
    focal_alpha: float = 0.25           # Focal Loss class weight for AI class
    # SupCon weights per stage: loss = (1-w)*CE + w*SupCon
    supcon_weight_stage1: float = 0.3   # Stage 1: 70% CE + 30% SupCon
    supcon_weight_stage2: float = 0.5   # Stage 2: 50% CE + 50% SupCon
    supcon_temperature: float = 0.1     # 0.07→0.1: less sharp, better gradients

    # SAM (Sharpness Aware Minimization) — Stage 2 only
    use_sam: bool = False
    sam_rho: float = 0.05

    # Checkpoint
    checkpoint_dir: str = "outputs/checkpoints"
    best_model_name: str = "best_model.pth"


@dataclass
class AugConfig:
    # Geometric augmentations
    random_resized_crop: bool = True
    random_horizontal_flip: float = 0.5
    random_vertical_flip: float = 0.1
    random_rotation: int = 15           # degrees

    # Color augmentations
    color_jitter_brightness: float = 0.3
    color_jitter_contrast: float = 0.3
    color_jitter_saturation: float = 0.3
    color_jitter_hue: float = 0.1
    grayscale_prob: float = 0.05

    # Advanced augmentations
    mixup_alpha: float = 0.4
    cutmix_alpha: float = 1.0
    mixup_prob: float = 0.3             # probability of applying MixUp per batch
    cutmix_prob: float = 0.3            # probability of applying CutMix per batch


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    aug: AugConfig = field(default_factory=AugConfig)

    output_dir: str = "outputs"
    plots_dir: str = "outputs/plots"
    gradcam_dir: str = "outputs/gradcam"


# Singleton config object
cfg = Config()
