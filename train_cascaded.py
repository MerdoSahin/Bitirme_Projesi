"""
Kademeli (Cascaded) ikili siniflandirici egitimi.

Model 1: Real vs Fake  (real=0, ai+deepfake=1)
Model 2: AI vs Deepfake  (ai=0, deepfake=1)  — sadece sahte orneklerle

Cikti dosyalari:
  outputs/checkpoints/best_model_real_fake.pth
  outputs/checkpoints/best_model_fake_clf.pth
"""
import os, sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from src.config import cfg
from src.model import DualBranchDetector, count_parameters
from src.dataset import AIDetectionDataset
from src.train import train_stage, set_seed
from src.utils import get_device, MetricTracker


# ---------------------------------------------------------------------------
# Dataset wrappers
# ---------------------------------------------------------------------------

class BinaryRealFakeDataset(Dataset):
    """Yeniden etiketler: real=0, (ai + deepfake)=1."""

    _MAP = {0: 0, 1: 1, 2: 1}

    def __init__(self, base: AIDetectionDataset):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        s, f, lbl = self.base[idx]
        return s, f, self._MAP[lbl]

    def get_class_weights(self):
        labels = [self._MAP[s[1]] for s in self.base.samples]
        counts = np.bincount(labels)
        w = 1.0 / (counts + 1e-6)
        return torch.tensor([w[l] for l in labels], dtype=torch.float)


class BinaryFakeTypeDataset(Dataset):
    """Sadece sahte ornekler: ai=0, deepfake=1."""

    def __init__(self, base: AIDetectionDataset):
        self.base = base
        self.indices = [i for i, (_, lbl) in enumerate(base.samples) if lbl in (1, 2)]
        self._map = {1: 0, 2: 1}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        s, f, lbl = self.base[self.indices[idx]]
        return s, f, self._map[lbl]

    def get_class_weights(self):
        labels = [self._map[self.base.samples[i][1]] for i in self.indices]
        counts = np.bincount(labels)
        w = 1.0 / (counts + 1e-6)
        return torch.tensor([w[l] for l in labels], dtype=torch.float)


# ---------------------------------------------------------------------------
# Loader factory
# ---------------------------------------------------------------------------

def build_loader(dataset, split: str, batch_size: int) -> DataLoader:
    nw = cfg.data.num_workers
    persistent = nw > 0
    kwargs = dict(
        num_workers=nw,
        pin_memory=cfg.data.pin_memory,
        persistent_workers=persistent,
        multiprocessing_context="spawn" if nw > 0 else None,
    )
    if split == "train":
        sw = dataset.get_class_weights()
        sampler = WeightedRandomSampler(sw, len(sw), replacement=True)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                          drop_last=True, **kwargs)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, **kwargs)


# ---------------------------------------------------------------------------
# Train one cascaded model (Stage 1 + Stage 2)
# ---------------------------------------------------------------------------

def train_model(model, loaders, ckpt_dir: str, model_name: str, device):
    cfg.train.checkpoint_dir = ckpt_dir
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

    tracker = MetricTracker()
    model = train_stage(model, loaders["train"], loaders["val"],
                        stage=1, device=device, tracker=tracker)
    model = train_stage(model, loaders["train"], loaders["val"],
                        stage=2, device=device, tracker=tracker)

    out_path = f"outputs/checkpoints/{model_name}"
    torch.save({"state_dict": model.state_dict(), "num_classes": 2}, out_path)
    print(f"\n  Kaydedildi: {out_path}")
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    device = get_device()
    set_seed(cfg.train.seed)

    data_root = cfg.data.data_root
    Path("outputs/checkpoints").mkdir(parents=True, exist_ok=True)

    # Load base datasets
    print("Veri setleri yukleniyor...")
    base = {}
    for split in ("train", "val", "test"):
        split_root = Path(data_root) / split
        if split_root.exists():
            base[split] = AIDetectionDataset(root=str(split_root), split=split)
            print(f"  {split}: {len(base[split])} ornek")

    # ══════════════════════════════════════════════════════════
    # Model 1: Real vs Fake
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("  MODEL 1: Real vs Fake")
    print("=" * 60)

    rf_loaders = {
        split: build_loader(BinaryRealFakeDataset(base[split]), split,
                            cfg.train.stage1_batch_size)
        for split in ("train", "val") if split in base
    }
    n_real = sum(1 for s in base["train"].samples if s[1] == 0)
    n_fake = sum(1 for s in base["train"].samples if s[1] in (1, 2))
    print(f"  Train: real={n_real}  fake={n_fake}")

    model1 = DualBranchDetector(freeze_backbone=True, num_classes=2).to(device)
    total, tr = count_parameters(model1)
    print(f"  Parametreler: {total/1e6:.2f}M toplam, {tr/1e6:.2f}M egitilecek (S1)")

    train_model(model1, rf_loaders, "outputs/checkpoints/real_fake",
                "best_model_real_fake.pth", device)

    # ══════════════════════════════════════════════════════════
    # Model 2: AI vs Deepfake
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("  MODEL 2: AI vs Deepfake")
    print("=" * 60)

    ft_loaders = {
        split: build_loader(BinaryFakeTypeDataset(base[split]), split,
                            cfg.train.stage1_batch_size)
        for split in ("train", "val") if split in base
    }
    n_ai = sum(1 for s in base["train"].samples if s[1] == 1)
    n_df = sum(1 for s in base["train"].samples if s[1] == 2)
    print(f"  Train: ai={n_ai}  deepfake={n_df}")

    model2 = DualBranchDetector(freeze_backbone=True, num_classes=2).to(device)
    train_model(model2, ft_loaders, "outputs/checkpoints/fake_clf",
                "best_model_fake_clf.pth", device)

    # Reset
    cfg.train.checkpoint_dir = "outputs/checkpoints"
    print("\nKademeli egitim tamamlandi!")
    print("  Model 1 (real/fake): outputs/checkpoints/best_model_real_fake.pth")
    print("  Model 2 (ai/deepfake): outputs/checkpoints/best_model_fake_clf.pth")
    print("\nSimdi app.py'yi yeniden baslatin.")


if __name__ == "__main__":
    main()
