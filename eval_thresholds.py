"""
Farkli esiklerle test seti uzerinde deepfake recall / precision analizi.
"""
import os, sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader

from src.config import cfg
from src.model import DualBranchDetector
from src.dataset import AIDetectionDataset
from src.utils import get_device, load_checkpoint

device = get_device()

# Load model
model = DualBranchDetector(freeze_backbone=False).to(device)
load_checkpoint(model, "outputs/checkpoints/best_model.pth", device)
model.eval()

# Load test set
test_ds = AIDetectionDataset(root="data/processed/test", split="val")
loader  = DataLoader(test_ds, batch_size=64, shuffle=False,
                     num_workers=0, pin_memory=False)

# Collect probabilities and labels
all_probs  = []
all_labels = []

with torch.no_grad():
    for spatial, freq, labels in loader:
        spatial = spatial.to(device)
        freq    = freq.to(device)
        logits  = model(spatial, freq)
        probs   = F.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.extend(labels.numpy().tolist())

all_probs  = np.vstack(all_probs)   # [N, 3]: real, ai, deepfake
all_labels = np.array(all_labels)

print(f"\nTest seti: {len(all_labels)} ornek")
print(f"  real={( all_labels==0).sum()}  ai={(all_labels==1).sum()}  deepfake={(all_labels==2).sum()}")

# ── Threshold sweep ─────────────────────────────────────────────────────────
AI_THRESH = 0.2634   # AI esigini sabit tut

print("\n" + "-"*65)
print(f"{'DF Esik':>8} | {'DF Recall':>10} | {'DF Precision':>12} | {'Real Acc':>9} | {'Overall':>8}")
print("-"*65)

for df_thresh in [0.05, 0.08, 0.10, 0.12, 0.15, 0.1812, 0.20, 0.25, 0.30]:
    preds = []
    for p in all_probs:
        if p[2] >= df_thresh:
            preds.append(2)
        elif p[1] >= AI_THRESH:
            preds.append(1)
        else:
            preds.append(0)
    preds = np.array(preds)

    # Deepfake recall & precision
    df_mask = (all_labels == 2)
    df_pred = (preds == 2)
    recall    = df_pred[df_mask].sum() / df_mask.sum()
    if df_pred.sum() > 0:
        precision = (all_labels[df_pred] == 2).sum() / df_pred.sum()
    else:
        precision = 0.0

    # Real accuracy (among real samples, how many predicted correctly)
    real_mask = (all_labels == 0)
    real_acc  = (preds[real_mask] == 0).sum() / real_mask.sum()

    overall = (preds == all_labels).sum() / len(all_labels)

    marker = " <- mevcut" if abs(df_thresh - 0.1812) < 0.001 else ""
    print(f"  {df_thresh:>6.4f} | {recall:>10.1%} | {precision:>12.1%} | {real_acc:>9.1%} | {overall:>8.1%}{marker}")

print("-"*65)

# ── En iyi eşiği bul (recall >= 90% kısıtıyla max precision) ────────────────
best_thresh = None
best_score  = -1
for df_thresh in np.arange(0.02, 0.30, 0.01):
    preds = []
    for p in all_probs:
        preds.append(2 if p[2] >= df_thresh else (1 if p[1] >= AI_THRESH else 0))
    preds = np.array(preds)

    df_mask   = (all_labels == 2)
    recall    = (preds[df_mask] == 2).sum() / df_mask.sum()
    if (preds == 2).sum() > 0:
        precision = (all_labels[preds == 2] == 2).sum() / (preds == 2).sum()
    else:
        precision = 0.0

    if recall >= 0.90 and precision > best_score:
        best_score  = precision
        best_thresh = df_thresh

if best_thresh:
    print(f"\nRecall >= 90% kisiti ile en iyi esik: {best_thresh:.2f}")
    print(f"  -> Bu esigi kullanmak ister misiniz?")
    print(f"     Komut: python -c \"import json; d=json.load(open('outputs/thresholds.json')); d['deepfake_threshold']={best_thresh:.2f}; json.dump(d, open('outputs/thresholds.json','w'), indent=2)\"")
else:
    print("\n90% recall hedefine ulasilamadi — daha agresif esik gerekebilir.")
