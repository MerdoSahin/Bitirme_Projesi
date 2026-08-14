"""
Fine-tune: sadece Fusion + Classifier katmanlarini egit.

  spatial_branch  (EfficientNet-B3)  : DONDURULMUS
  frequency_branch (SpectralCNN-40ch): DONDURULMUS
  fusion           (CrossAttention)  : EGITILECEK
  classifier       (Sequential)      : EGITILECEK
  proj_head                          : DONDURULMUS

Veri: data/processed/train/ + data/processed/val/
      (collect_diverse_data.py sonrasi calistirilmali)

Kullanim:
    python fine_tune.py
    python fine_tune.py --epochs 20 --lr 3e-4
    python fine_tune.py --unfreeze-freq   # freq branch son katmaninida ac
"""
import os, sys, json, time, argparse
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.model   import DualBranchDetector
from src.dataset import AIDetectionDataset
from src.utils   import get_device

CHECKPOINT_IN  = ROOT / 'outputs/checkpoints/best_model.pth'
CHECKPOINT_OUT = ROOT / 'outputs/checkpoints/best_model_finetuned.pth'
THRESHOLDS     = ROOT / 'outputs/thresholds.json'
TRAIN_DIR      = ROOT / 'data/processed/train'
VAL_DIR        = ROOT / 'data/processed/val'
CLASS_NAMES    = ['real', 'ai', 'deepfake']


def load_model(device: torch.device, unfreeze_freq: bool, unfreeze_spatial: int = 0) -> nn.Module:
    print("[1/4] Model yukleniyor...")
    ckpt  = torch.load(str(CHECKPOINT_IN), map_location=device, weights_only=False)
    model = DualBranchDetector(freeze_backbone=False, num_classes=3)

    state = ckpt.get('state_dict', ckpt.get('model_state_dict', ckpt))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  UYARI: {len(missing)} eksik katman.")

    # Tum parametreleri dondur
    for p in model.parameters():
        p.requires_grad = False

    # Sadece fusion + classifier ac
    for p in model.fusion.parameters():
        p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True

    if unfreeze_freq:
        # Tum frequency branch ac (SpectralCNN tam adaptasyon)
        for p in model.frequency_branch.parameters():
            p.requires_grad = True
        print("  Frequency branch: TAMAMI acildi")

    if unfreeze_spatial > 0:
        # EfficientNet-B3 son N blogunu ac (unfreeze_last_n_blocks kullan)
        model.spatial_branch.unfreeze_last_n_blocks(unfreeze_spatial)
        # Ayrica spatial_branch.pool da acilsin
        for p in model.spatial_branch.pool.parameters():
            p.requires_grad = True
        print(f"  Spatial branch: son {unfreeze_spatial} blok acildi")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Egitilecek: {trainable/1e6:.2f}M / {total/1e6:.2f}M parametre")
    print(f"  Checkpoint: epoch={ckpt.get('epoch','?')}  stage={ckpt.get('stage','?')}")
    print(f"  Checkpoint val metrics: {ckpt.get('metrics', {})}")

    return model.to(device)


def make_loaders(batch_size: int):
    print("[2/4] Dataset yukleniyor...")
    train_ds = AIDetectionDataset(str(TRAIN_DIR), split='train')
    val_ds   = AIDetectionDataset(str(VAL_DIR),   split='val')

    # Sinif agirliklarini hesapla (dengesizligi gider)
    counts  = [sum(1 for _ in (TRAIN_DIR / c).iterdir()
                   if _.suffix.lower() in ('.jpg', '.jpeg', '.png'))
               for c in CLASS_NAMES]
    max_cnt = max(counts)
    weights = torch.tensor([max_cnt / c for c in counts], dtype=torch.float)
    print(f"  Train: {len(train_ds)} gorsel  |  counts: {dict(zip(CLASS_NAMES, counts))}")
    print(f"  Sinif agirliklari: {dict(zip(CLASS_NAMES, [f'{w:.2f}' for w in weights.tolist()]))}")
    print(f"  Val:   {len(val_ds)} gorsel")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True, drop_last=True,
        persistent_workers=True, prefetch_factor=2,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=True,
        persistent_workers=True, prefetch_factor=2,
    )
    return train_loader, val_loader, weights


def train(args):
    device = get_device()
    print(f"Device: {device}\n")

    model = load_model(device, args.unfreeze_freq, args.unfreeze_spatial)
    train_loader, val_loader, class_weights = make_loaders(args.batch_size)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=0.05,
    )
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05,
    )

    print(f"\n[3/4] Fine-tune basliyor: {args.epochs} epoch, LR={args.lr}\n")

    best_val_acc = 0.0
    best_val_loss = float('inf')
    patience_cnt  = 0

    for epoch in range(1, args.epochs + 1):
        # ── Train ──────────────────────────────────────────────
        model.train()
        t0 = time.time()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for spatial, freq, labels in train_loader:
            spatial = spatial.to(device, non_blocking=True)
            freq    = freq.to(device,    non_blocking=True)
            labels  = labels.to(device,  non_blocking=True)

            optimizer.zero_grad()
            logits = model(spatial, freq)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss    += loss.item() * labels.size(0)
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_total   += labels.size(0)

        scheduler.step()

        # ── Val ────────────────────────────────────────────────
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for spatial, freq, labels in val_loader:
                spatial = spatial.to(device, non_blocking=True)
                freq    = freq.to(device,    non_blocking=True)
                labels  = labels.to(device,  non_blocking=True)
                logits  = model(spatial, freq)
                loss    = criterion(logits, labels)
                val_loss    += loss.item() * labels.size(0)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total   += labels.size(0)

        t_loss = train_loss / train_total
        t_acc  = train_correct / train_total
        v_loss = val_loss / val_total
        v_acc  = val_correct / val_total
        elapsed = time.time() - t0

        marker = ''
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_val_acc  = v_acc
            patience_cnt  = 0
            _save_checkpoint(model, epoch, v_loss, v_acc)
            marker = ' <-- BEST'
        else:
            patience_cnt += 1

        print(f"  Epoch {epoch:3d}/{args.epochs}  "
              f"train_loss={t_loss:.4f}  train_acc={t_acc:.4f}  "
              f"val_loss={v_loss:.4f}  val_acc={v_acc:.4f}  "
              f"({elapsed:.0f}s){marker}")

        if patience_cnt >= args.patience:
            print(f"  Early stopping (patience={args.patience})")
            break

    print(f"\n[4/4] Tamamlandi! En iyi val_acc={best_val_acc:.4f}")
    print(f"  Checkpoint: {CHECKPOINT_OUT}")
    print(f"\nSonraki: python eval_wild.py")


def _save_checkpoint(model: nn.Module, epoch: int, val_loss: float, val_acc: float):
    # Eski checkpoint'ten threshold bilgilerini koru
    orig_ckpt = torch.load(str(CHECKPOINT_IN), map_location='cpu', weights_only=False)
    thr_ai = thr_df = 0.40
    if THRESHOLDS.exists():
        with open(THRESHOLDS) as f:
            thr = json.load(f)
        thr_ai = thr.get('ai_threshold', 0.40)
        thr_df = thr.get('deepfake_threshold', 0.40)

    torch.save({
        'epoch':          epoch,
        'stage':          'finetune',
        'state_dict':     model.state_dict(),
        'metrics':        {'loss': val_loss, 'accuracy': val_acc},
        'ai_threshold':   thr_ai,
        'deepfake_threshold': thr_df,
        # Orijinal checkpoint bilgilerini de koru
        'orig_epoch':     orig_ckpt.get('epoch'),
        'orig_metrics':   orig_ckpt.get('metrics'),
    }, str(CHECKPOINT_OUT))


def main():
    parser = argparse.ArgumentParser(description='Fusion+Classifier fine-tune')
    parser.add_argument('--epochs',       type=int,   default=15)
    parser.add_argument('--lr',           type=float, default=2e-4)
    parser.add_argument('--batch-size',   type=int,   default=32)
    parser.add_argument('--patience',     type=int,   default=5,
                        help='Early stopping patience (default: 5)')
    parser.add_argument('--unfreeze-freq', action='store_true',
                        help='Frequency branch tamami ac')
    parser.add_argument('--unfreeze-spatial', type=int, default=0,
                        help='EfficientNet-B3 son N blogunu ac (0=kapali, 2=son 2 blok, 4=son 4 blok)')
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()
