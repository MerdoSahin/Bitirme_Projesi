"""
Dual-Branch Hybrid Architecture for AI Image Detection.

Architecture overview:
─────────────────────────────────────────────────────────────
                      Input Image
                     /            \
          Spatial Branch       Frequency Branch
         (EfficientNet-B3)    (Custom Spectral CNN)
               |                      |
         [B, 1536]               [B, 256]
                     \            /
                   Cross-Attention Fusion
                         |
                    [B, 512] → [B, 128] → [B, 2]
─────────────────────────────────────────────────────────────

Design Rationale
----------------
• EfficientNet-B3 is the spatial backbone: stronger than B0 with ~12M
  params, still compact enough for transfer learning on mid-size datasets.

• The frequency branch is a lightweight custom CNN operating on a 4-channel
  input: 1 FFT log-magnitude + 3 SRM (Steganalysis Rich Model) residual
  channels.  SRM high-pass filters expose generation artifacts invisible to
  the human eye; combining them with FFT gives complementary spectral cues.

• Cross-attention fusion gates each branch's contribution based on the
  other's representation, allowing the model to up-weight frequency cues
  when spatial cues are ambiguous (e.g., photorealistic diffusion outputs).

• ProjectionHead enables Supervised Contrastive Learning in Stage 2,
  pulling same-class embeddings together in a low-dimensional sphere.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Tuple, Optional

from .config import cfg


# ---------------------------------------------------------------------------
# Spatial Branch
# ---------------------------------------------------------------------------

class SpatialBranch(nn.Module):
    """
    EfficientNet-B3 backbone for spatial (RGB) feature extraction.

    The final classification head is removed; we expose:
      • pooled_features:   [B, 1536]   (for fusion)
      • feature_maps:      [B, 1536, H, W]  (for Grad-CAM)
    """

    def __init__(self, pretrained: bool = True, freeze_backbone: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            cfg.model.backbone,
            pretrained=pretrained,
            num_classes=0,          # remove classification head
            global_pool="",         # disable global pooling → keep spatial maps
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.feature_dim = cfg.model.spatial_feature_dim   # 1536 for EfficientNet-B3

        if freeze_backbone:
            self._freeze_all()

    def _freeze_all(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int = 3):
        """Unfreeze last n blocks of EfficientNet for Stage-2 fine-tuning."""
        blocks = list(self.backbone.blocks)
        for block in blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True
        # Always unfreeze the conv_head
        for param in self.backbone.conv_head.parameters():
            param.requires_grad = True
        for param in self.backbone.bn2.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            pooled:     [B, 1536]       — fused into classifier
            feat_maps:  [B, 1536, H, W] — used by Grad-CAM
        """
        feat_maps = self.backbone(x)          # [B, 1536, H, W]
        pooled = self.pool(feat_maps).flatten(1)  # [B, 1536]
        return pooled, feat_maps


# ---------------------------------------------------------------------------
# Frequency Branch
# ---------------------------------------------------------------------------

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation channel attention (Hu et al., 2018).

    Recalibrates channel-wise feature responses by:
      1. Squeeze: global avg-pool → scalar per channel
      2. Excite: two FC layers (reduce → expand) with sigmoid gate
      3. Scale: multiply input channels by gating weights

    Applied after the last SpectralCNNBlock so the model learns which
    frequency-domain channels (FFT vs SRM residuals at high-level) are
    most informative for the current image.
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        reduced = max(channels // reduction, 1)
        self.excite = nn.Sequential(
            nn.Linear(channels, reduced),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, _, _ = x.shape
        s = self.squeeze(x).view(B, C)          # [B, C]
        e = self.excite(s).view(B, C, 1, 1)     # [B, C, 1, 1]
        return x * e


class StochasticDepth(nn.Module):
    """
    Stochastic Depth (Huang et al., 2016): randomly drops entire residual branches
    during training with probability `drop_prob`, scales at inference to preserve
    expected value (inverted dropout style).

    Applied to the conv branch of each SpectralCNNBlock.  Combined with residual
    shortcuts this acts as a strong regulariser for the frequency branch without
    needing a separate Dropout layer.
    """

    def __init__(self, drop_prob: float):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # [B, 1, 1, 1]
        noise = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x * noise / keep


class SpectralCNNBlock(nn.Module):
    """
    Conv block with residual shortcut + stochastic depth.

    Conv(3×3) → BN → StochasticDepth + Shortcut → ReLU

    Shortcut is a 1×1 conv projection when in_ch ≠ out_ch (identity otherwise).
    Residual connections improve gradient flow through the deep spectral CNN and
    let stochastic depth act as a proper path-dropout regulariser.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, drop_path: float = 0.0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.drop_path = StochasticDepth(drop_path) if drop_path > 0.0 else nn.Identity()
        self.shortcut  = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch or stride != 1 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.drop_path(self.bn(self.conv(x))) + self.shortcut(x), inplace=True)


class FrequencyBranch(nn.Module):
    """
    Lightweight CNN for spectral feature extraction.

    Input: 40-channel tensor [B, 40, 224, 224]
           ch  0    = FFT log-magnitude
           ch  1-30 = SRM noise residuals (30 kernels, 8 groups)
           ch 31-32 = DCT block energy + blocking score
           ch 33-34 = LBP radius-1/2 texture
           ch 35-38 = Gabor 4-orientation texture energy
           ch 39    = Gaussian noise residual
    Output: feature vector [B, 256]

    Network: 40 → 32 → 64 → 128 → 256 channels
             MaxPool×2 after each block → 112 → 56 → 28 → 14
             StochasticDepth scheduled 0.0 → 0.15 across blocks
             SEBlock channel attention → GlobalAvgPool → 256-d vector
    """

    def __init__(self):
        super().__init__()
        self.feature_dim = cfg.model.freq_feature_dim  # 256
        in_ch = cfg.model.freq_in_channels             # 40

        self.features = nn.Sequential(
            SpectralCNNBlock(in_ch, 32,  drop_path=0.00),
            nn.MaxPool2d(2),                             # 112
            SpectralCNNBlock(32,   64,  drop_path=0.05),
            nn.MaxPool2d(2),                             # 56
            SpectralCNNBlock(64,   128, drop_path=0.10),
            nn.MaxPool2d(2),                             # 28
            SpectralCNNBlock(128,  256, drop_path=0.15),
            nn.MaxPool2d(2),                             # 14
            SEBlock(256),                                # channel attention
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            pooled:     [B, 256]         — fused into classifier
            feat_maps:  [B, 256, 14, 14] — used by Grad-CAM
        """
        feat_maps = self.features(x)                     # [B, 256, 14, 14]
        pooled = self.pool(feat_maps).flatten(1)          # [B, 256]
        return pooled, feat_maps


# ---------------------------------------------------------------------------
# Projection Head (Supervised Contrastive Learning)
# ---------------------------------------------------------------------------

class ProjectionHead(nn.Module):
    """
    MLP projection head for Supervised Contrastive Learning (Stage 2).

    Maps the 512-dim fused representation to a 128-dim unit-sphere embedding.
    Following SimCLR/SupCon convention: 2-layer MLP with ReLU, then L2-norm.

    Input:  [B, fusion_dim=512]
    Output: [B, proj_dim=128]  (L2-normalised)
    """

    def __init__(self, in_dim: int = 512, hidden_dim: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return F.normalize(z, dim=-1)


# ---------------------------------------------------------------------------
# Cross-Attention Fusion
# ---------------------------------------------------------------------------

class CrossAttentionFusion(nn.Module):
    """
    Scaled dot-product cross-attention between spatial and frequency features.

    Given two feature vectors s ∈ R^{d_s} and f ∈ R^{d_f}:
      • Project both to a common dimension d_attn
      • Compute attention weight: α = softmax(s_proj · f_proj^T / √d_attn)
      • Gated output: [α·s ; (1-α)·f]  — each branch weighted by relevance
      • Concatenate and project to fusion_dim

    This lets the model dynamically suppress a branch that provides
    little signal for a given image (e.g., pure noise images where
    frequency cues dominate).
    """

    def __init__(
        self,
        spatial_dim: int,
        freq_dim: int,
        fusion_dim: int = 512,
        attn_dim: int = 128,
    ):
        super().__init__()
        self.attn_dim = attn_dim

        # Projections for attention score computation
        self.q_proj = nn.Linear(spatial_dim, attn_dim)
        self.k_proj = nn.Linear(freq_dim, attn_dim)

        # Final projection
        total_dim = spatial_dim + freq_dim
        self.out_proj = nn.Sequential(
            nn.Linear(total_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )

    def forward(
        self,
        spatial_feat: torch.Tensor,   # [B, 1280]
        freq_feat: torch.Tensor,      # [B, 256]
    ) -> torch.Tensor:
        # Attention gate: how much should spatial attend to freq signal?
        q = self.q_proj(spatial_feat)                          # [B, attn_dim]
        k = self.k_proj(freq_feat)                             # [B, attn_dim]
        alpha = torch.sigmoid(
            (q * k).sum(dim=-1, keepdim=True) / (self.attn_dim ** 0.5)
        )                                                       # [B, 1]
        # Optional: clamp alpha to boost spatial branch weight at inference
        _min_alpha = getattr(self, 'min_alpha', 0.0)
        if _min_alpha > 0.0:
            alpha = alpha.clamp(min=_min_alpha)
        self.last_alpha = float(alpha.detach().mean().item())  # for post-hoc inspection

        # Gate each branch
        gated_spatial = alpha * spatial_feat
        gated_freq = (1.0 - alpha) * freq_feat

        fused = torch.cat([gated_spatial, gated_freq], dim=-1)  # [B, 1280+256]
        return self.out_proj(fused)                              # [B, 512]


# ---------------------------------------------------------------------------
# Full Dual-Branch Model
# ---------------------------------------------------------------------------

class DualBranchDetector(nn.Module):
    """
    Complete AI-image detector with dual-branch + attention fusion.

    Parameters
    ----------
    freeze_backbone : bool
        Whether to freeze the EfficientNet backbone (Stage-1 training).
    """

    def __init__(self, freeze_backbone: bool = True, num_classes: int = None):
        super().__init__()
        _num_classes = num_classes if num_classes is not None else cfg.model.num_classes

        self.spatial_branch = SpatialBranch(
            pretrained=cfg.model.backbone_pretrained,
            freeze_backbone=freeze_backbone,
        )
        self.frequency_branch = FrequencyBranch()

        self.fusion = CrossAttentionFusion(
            spatial_dim=self.spatial_branch.feature_dim,
            freq_dim=self.frequency_branch.feature_dim,
            fusion_dim=cfg.model.fusion_hidden_dim,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(cfg.model.fusion_dropout),
            nn.Linear(cfg.model.fusion_hidden_dim, cfg.model.classifier_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.model.classifier_dropout),
            nn.Linear(cfg.model.classifier_hidden_dim, _num_classes),
        )

        self.proj_head = ProjectionHead(
            in_dim=cfg.model.fusion_hidden_dim,
            hidden_dim=256,
            out_dim=cfg.model.proj_dim,
        )

        self._init_classifier_weights()

    def _init_classifier_weights(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def freeze_freq_branch(self):
        """Freeze SpectralCNN in Stage 1 — prevents one-sided gradient flow
        through CrossAttention when EfficientNet is also frozen."""
        for param in self.frequency_branch.parameters():
            param.requires_grad = False

    def unfreeze_freq_branch(self):
        for param in self.frequency_branch.parameters():
            param.requires_grad = True

    def unfreeze_for_stage2(self):
        """Stage 2: unfreeze last backbone blocks + full frequency branch.
        Both branches trained simultaneously; freq LR = backbone_LR × 0.5
        (set in build_optimizer)."""
        self.spatial_branch.unfreeze_last_n_blocks(cfg.train.unfreeze_last_n_blocks)
        self.unfreeze_freq_branch()

    def forward(
        self,
        spatial_input: torch.Tensor,   # [B, 3, 224, 224]
        freq_input: torch.Tensor,      # [B, 4, 224, 224]
    ) -> torch.Tensor:
        spatial_feat, _ = self.spatial_branch(spatial_input)
        freq_feat, _ = self.frequency_branch(freq_input)
        fused = self.fusion(spatial_feat, freq_feat)
        logits = self.classifier(fused)
        return logits

    def forward_with_proj(
        self,
        spatial_input: torch.Tensor,
        freq_input: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning logits + projection head output for SupCon loss.

        Returns: (logits [B,2], proj [B, proj_dim] L2-normalised)
        """
        spatial_feat, _ = self.spatial_branch(spatial_input)
        freq_feat, _ = self.frequency_branch(freq_input)
        fused = self.fusion(spatial_feat, freq_feat)
        logits = self.classifier(fused)
        proj = self.proj_head(fused)
        return logits, proj

    def forward_with_maps(
        self,
        spatial_input: torch.Tensor,
        freq_input: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass that also returns intermediate feature maps for Grad-CAM.

        Returns: (logits, spatial_feat_maps, freq_feat_maps)
        """
        spatial_feat, spatial_maps = self.spatial_branch(spatial_input)
        freq_feat, freq_maps = self.frequency_branch(freq_input)
        fused = self.fusion(spatial_feat, freq_feat)
        logits = self.classifier(fused)
        return logits, spatial_maps, freq_maps


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Returns (total, trainable) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
