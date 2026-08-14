"""
AI sinifi icin farkli esiklerle recall / precision analizi.
Mevcut deepfake esigini sabit tutarak AI esigini tarar.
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

model = DualBranchDetector(freeze_backbone=False).to(device)
load_checkpoint(model, "outputs/checkpoints/best_model.pth", device)
model.eval()

test_ds = AIDetectionDataset(root="data/processed/test", split="val")
loader  = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=False)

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

all_probs  = np.vstack(all_probs)
all_labels = np.array(all_labels)

print(f"\nTest seti: {len(all_labels)} ornek")
print(f"  real={( all_labels==0).sum()}  ai={(all_labels==1).sum()}  deepfake={(all_labels==2).sum()}")

DF_THRESH = 0.1812  # sabit tut

print("\n" + "-"*72)
print(f"{'AI Esik':>8} | {'AI Recall':>10} | {'AI Prec':>9} | {'Real Acc':>9} | {'Overall':>8} | {'F1-AI':>7}")
print("-"*72)

for ai_thresh in [0.10, 0.13, 0.15, 0.17, 0.20, 0.2634, 0.30, 0.35, 0.40]:
    preds = []
    for p in all_probs:
        if p[2] >= DF_THRESH:
            preds.append(2)
        elif p[1] >= ai_thresh:
            preds.append(1)
        else:
            preds.append(0)
    preds = np.array(preds)

    ai_mask = (all_labels == 1)
    ai_pred = (preds == 1)
    recall = ai_pred[ai_mask].sum() / ai_mask.sum()
    precision = (all_labels[ai_pred] == 1).sum() / ai_pred.sum() if ai_pred.sum() > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    real_mask = (all_labels == 0)
    real_acc  = (preds[real_mask] == 0).sum() / real_mask.sum()
    overall   = (preds == all_labels).sum() / len(all_labels)

    marker = " <- mevcut" if abs(ai_thresh - 0.2634) < 0.001 else ""
    print(f"  {ai_thresh:>6.4f} | {recall:>10.1%} | {precision:>9.1%} | {real_acc:>9.1%} | {overall:>8.1%} | {f1:>7.1%}{marker}")

print("-"*72)

# En iyi esigi bul: AI recall >= 90% ile max F1
best_thresh, best_f1 = None, -1
for ai_thresh in np.arange(0.05, 0.40, 0.005):
    preds = np.array([
        2 if p[2] >= DF_THRESH else (1 if p[1] >= ai_thresh else 0)
        for p in all_probs
    ])
    ai_mask = (all_labels == 1)
    ai_pred = (preds == 1)
    recall    = ai_pred[ai_mask].sum() / ai_mask.sum()
    precision = (all_labels[ai_pred] == 1).sum() / ai_pred.sum() if ai_pred.sum() > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    if recall >= 0.90 and f1 > best_f1:
        best_f1, best_thresh = f1, ai_thresh

if best_thresh is not None:
    print(f"\nAI Recall >= 90% ile en iyi esik: {best_thresh:.3f}  (F1={best_f1:.1%})")
    print(f"Guncelleme komutu:")
    print(f'  python -c "import json; d=json.load(open(\'outputs/thresholds.json\')); d[\'ai_threshold\']={best_thresh:.3f}; json.dump(d, open(\'outputs/thresholds.json\',\'w\'), indent=2)"')
else:
    print("\nAI Recall >= 90% hedefine ulasilamadi.")
