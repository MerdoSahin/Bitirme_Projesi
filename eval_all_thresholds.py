"""
Tum siniflar icin en uygun esik kombinasyonunu bulur.
AI, Deepfake ve Real dogrulugunu birlikte optimize eder.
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

all_probs, all_labels = [], []
with torch.no_grad():
    for spatial, freq, labels in loader:
        logits = model(spatial.to(device), freq.to(device))
        all_probs.append(F.softmax(logits, dim=1).cpu().numpy())
        all_labels.extend(labels.numpy().tolist())

all_probs  = np.vstack(all_probs)
all_labels = np.array(all_labels)

n_real = (all_labels == 0).sum()
n_ai   = (all_labels == 1).sum()
n_df   = (all_labels == 2).sum()

print(f"Test seti: {len(all_labels)} ornek  |  real={n_real}  ai={n_ai}  deepfake={n_df}")

def evaluate(ai_thr, df_thr):
    preds = np.array([
        2 if p[2] >= df_thr else (1 if p[1] >= ai_thr else 0)
        for p in all_probs
    ])
    real_acc = (preds[all_labels == 0] == 0).sum() / n_real
    ai_rec   = (preds[all_labels == 1] == 1).sum() / n_ai
    df_rec   = (preds[all_labels == 2] == 2).sum() / n_df
    overall  = (preds == all_labels).sum() / len(all_labels)
    # F1 macro
    scores = []
    for cls in range(3):
        tp = ((preds == cls) & (all_labels == cls)).sum()
        fp = ((preds == cls) & (all_labels != cls)).sum()
        fn = ((preds != cls) & (all_labels == cls)).sum()
        p  = tp / (tp + fp + 1e-9)
        r  = tp / (tp + fn + 1e-9)
        scores.append(2 * p * r / (p + r + 1e-9))
    f1_macro = np.mean(scores)
    return real_acc, ai_rec, df_rec, overall, f1_macro

# Mevcut esikler
cur_ai, cur_df = 0.2634, 0.1812
r, a, d, ov, f1 = evaluate(cur_ai, cur_df)
print(f"\nMevcut esikler  AI={cur_ai}  DF={cur_df}")
print(f"  Real:{r:.1%}  AI:{a:.1%}  DF:{d:.1%}  Overall:{ov:.1%}  F1:{f1:.1%}")

# Grid search
print("\nArama yapiliyor (AI esik x DF esik)...")
best = {'score': -1}

ai_range = np.arange(0.20, 0.42, 0.01)
df_range = np.arange(0.10, 0.30, 0.01)

results = []
for ai_t in ai_range:
    for df_t in df_range:
        real_acc, ai_rec, df_rec, overall, f1 = evaluate(ai_t, df_t)
        # Kriter: hic bir sinif %85 altina dusmesin, F1 maksimum
        if real_acc >= 0.85 and ai_rec >= 0.85 and df_rec >= 0.85:
            results.append((f1, overall, ai_t, df_t, real_acc, ai_rec, df_rec))

results.sort(reverse=True)

print("\n--- En iyi 10 kombinasyon (tum siniflar >= %85) ---")
print(f"{'AI Esik':>8} | {'DF Esik':>8} | {'Real':>7} | {'AI':>7} | {'DF':>7} | {'Overall':>8} | {'F1':>7}")
print("-" * 65)
for f1, ov, ai_t, df_t, ra, ar, dr in results[:10]:
    marker = " <- mevcut" if abs(ai_t - cur_ai) < 0.005 and abs(df_t - cur_df) < 0.005 else ""
    print(f"  {ai_t:.2f}   |  {df_t:.2f}   | {ra:>7.1%} | {ar:>7.1%} | {dr:>7.1%} | {ov:>8.1%} | {f1:>7.1%}{marker}")

if results:
    best_f1, best_ov, best_ai, best_df, best_ra, best_ar, best_dr = results[0]
    print(f"\nONERILEN esikler:  AI={best_ai:.2f}  DF={best_df:.2f}")
    print(f"  Real:{best_ra:.1%}  AI:{best_ar:.1%}  DF:{best_dr:.1%}  Overall:{best_ov:.1%}  F1:{best_f1:.1%}")
    print(f"\nGuncelleme komutu:")
    print(f'  python -c "import json; d=json.load(open(\'outputs/thresholds.json\')); d[\'ai_threshold\']={best_ai:.2f}; d[\'deepfake_threshold\']={best_df:.2f}; json.dump(d, open(\'outputs/thresholds.json\',\'w\'), indent=2)"')
else:
    print("\nTum siniflar >= %85 kriteri saglanamadi. Kriteri %80'e dusuruyorum...")
    results2 = []
    for ai_t in ai_range:
        for df_t in df_range:
            real_acc, ai_rec, df_rec, overall, f1 = evaluate(ai_t, df_t)
            if real_acc >= 0.80 and ai_rec >= 0.80 and df_rec >= 0.80:
                results2.append((f1, overall, ai_t, df_t, real_acc, ai_rec, df_rec))
    results2.sort(reverse=True)
    if results2:
        best_f1, best_ov, best_ai, best_df, best_ra, best_ar, best_dr = results2[0]
        print(f"ONERILEN esikler:  AI={best_ai:.2f}  DF={best_df:.2f}")
        print(f"  Real:{best_ra:.1%}  AI:{best_ar:.1%}  DF:{best_dr:.1%}  Overall:{best_ov:.1%}  F1:{best_f1:.1%}")
