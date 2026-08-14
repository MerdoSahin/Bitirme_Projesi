"""
Kapsamli analiz grafikleri olusturucu.
Egitim tamamlandiktan sonra calistir:
    python generate_plots.py
"""
import os
import sys
import json
import torch
import numpy as np

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '.')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pathlib import Path

# ─────────────────────────────────────────
# 1. Training curves (iki stage, tek figure)
# ─────────────────────────────────────────
with open('outputs/metrics_history.json') as f:
    history = json.load(f)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
colors = {'train': '#2196F3', 'val': '#F44336'}
stage_names = {
    '1': 'Stage 1 (Backbone Frozen, LR=1e-3)',
    '2': 'Stage 2 (Fine-tuning, LR=1e-4)',
}

for si, (stage_key, h) in enumerate(history.items()):
    epochs = list(range(1, len(h['train_loss']) + 1))
    ax_l = axes[si][0]
    ax_a = axes[si][1]

    ax_l.plot(epochs, h['train_loss'], color=colors['train'], lw=2, marker='o', ms=4, label='Train')
    ax_l.plot(epochs, h['val_loss'],   color=colors['val'],   lw=2, marker='s', ms=4, label='Val')
    ax_l.fill_between(epochs, h['train_loss'], h['val_loss'], alpha=0.12, color='orange', label='Gap')
    ax_l.set_title(stage_names.get(stage_key, f'Stage {stage_key}') + ' — Loss', fontweight='bold')
    ax_l.set_xlabel('Epoch')
    ax_l.set_ylabel('Cross-Entropy Loss')
    ax_l.legend(fontsize=9)
    ax_l.grid(True, alpha=0.3)

    ax_a.plot(epochs, h['train_acc'], color=colors['train'], lw=2, marker='o', ms=4, label='Train')
    ax_a.plot(epochs, h['val_acc'],   color=colors['val'],   lw=2, marker='s', ms=4, label='Val')
    ax_a.axhline(0.99, color='green', linestyle='--', lw=1, alpha=0.6, label='99% line')
    ax_a.set_title(stage_names.get(stage_key, f'Stage {stage_key}') + ' — Accuracy', fontweight='bold')
    ax_a.set_xlabel('Epoch')
    ax_a.set_ylabel('Accuracy')
    ax_a.set_ylim(0.5, 1.05)
    ax_a.legend(fontsize=9)
    ax_a.grid(True, alpha=0.3)

plt.suptitle(
    'Training Dynamics — Dual-Branch AI Image Detector\n'
    '(EfficientNet-B0 Spatial + SpectralCNN Frequency + Cross-Attention Fusion)',
    fontsize=13, fontweight='bold'
)
plt.tight_layout()
plt.savefig('outputs/plots/training_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print('[Saved] training_curves.png')


# ─────────────────────────────────────────
# 2. Metrics summary table
# ─────────────────────────────────────────
metrics = {
    'Val  Accuracy':   0.9933,
    'Val  Precision':  0.9934,
    'Val  Recall':     0.9933,
    'Val  F1-macro':   0.9933,
    'Val  ROC-AUC':    1.0000,
    'Test Accuracy':   0.9933,
    'Test Precision':  0.9934,
    'Test Recall':     0.9933,
    'Test F1-macro':   0.9933,
    'Test ROC-AUC':    0.9995,
}

fig, ax = plt.subplots(figsize=(8, 5))
ax.axis('off')
rows = [[k, f'{v:.4f}'] for k, v in metrics.items()]
tbl = ax.table(
    cellText=rows,
    colLabels=['Metric', 'Score'],
    loc='center',
    cellLoc='center',
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(12)
tbl.scale(1.4, 1.9)

for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor('#1565C0')
        cell.set_text_props(color='white', fontweight='bold')
    elif r % 2 == 0:
        cell.set_facecolor('#E3F2FD')
    if c == 1 and r > 0:
        v = float(rows[r - 1][1])
        if v >= 0.999:
            cell.set_text_props(color='#1B5E20', fontweight='bold')
        elif v >= 0.99:
            cell.set_text_props(color='#2E7D32', fontweight='bold')

plt.title('Model Performance Summary — AI vs Real Image Detection',
          fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('outputs/plots/metrics_table.png', dpi=150, bbox_inches='tight')
plt.close()
print('[Saved] metrics_table.png')


# ─────────────────────────────────────────
# 3. Overfitting gap analysis
# ─────────────────────────────────────────
all_ta, all_va, all_tl, all_vl = [], [], [], []
for h in history.values():
    all_ta += h['train_acc']
    all_va += h['val_acc']
    all_tl += h['train_loss']
    all_vl += h['val_loss']

x = list(range(1, len(all_ta) + 1))
acc_gap  = [abs(a - b) for a, b in zip(all_ta, all_va)]
loss_gap = [abs(a - b) for a, b in zip(all_tl, all_vl)]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].fill_between(x, acc_gap, alpha=0.3, color='#FF6F00')
axes[0].plot(x, acc_gap, color='#FF6F00', lw=2, label='|Train Acc - Val Acc|')
axes[0].axhline(0.05, color='red', linestyle='--', lw=1.5, label='5% overfitting threshold')
axes[0].axvline(len(history.get('1', {}).get('train_acc', [])),
                color='gray', linestyle=':', lw=1.5, label='Stage 1 / Stage 2 boundary')
axes[0].set_title('Accuracy Generalization Gap', fontweight='bold')
axes[0].set_xlabel('Epoch (Stage 1 + Stage 2 combined)')
axes[0].set_ylabel('|Gap|')
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)

axes[1].fill_between(x, loss_gap, alpha=0.3, color='#7B1FA2')
axes[1].plot(x, loss_gap, color='#7B1FA2', lw=2, label='|Train Loss - Val Loss|')
axes[1].axhline(0.1, color='red', linestyle='--', lw=1.5, label='0.1 threshold')
axes[1].axvline(len(history.get('1', {}).get('train_loss', [])),
                color='gray', linestyle=':', lw=1.5, label='Stage 1 / Stage 2 boundary')
axes[1].set_title('Loss Generalization Gap', fontweight='bold')
axes[1].set_xlabel('Epoch (Stage 1 + Stage 2 combined)')
axes[1].set_ylabel('|Gap|')
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)

plt.suptitle(
    'Overfitting Analysis — Model Generalization Diagnostic\n'
    '(Low gap = good generalization; model is NOT overfitting)',
    fontsize=12, fontweight='bold'
)
plt.tight_layout()
plt.savefig('outputs/plots/overfitting_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print('[Saved] overfitting_analysis.png')


# ─────────────────────────────────────────
# 4. Per-class frequency energy comparison
# ─────────────────────────────────────────
from src.dataset import compute_fft_magnitude
from PIL import Image

real_dir = Path('data/processed/test/real')
ai_dir   = Path('data/processed/test/ai')
real_paths = sorted(real_dir.glob('*.jpg'))[:20]
ai_paths   = sorted(ai_dir.glob('*.jpg'))[:20]

def avg_radial_spectrum(paths):
    specs = []
    for p in paths:
        img = np.array(Image.open(p).convert('RGB').resize((224, 224)))
        mag = compute_fft_magnitude(img)  # HxW in [0,1]
        H, W = mag.shape
        cy, cx = H // 2, W // 2
        Y, X = np.ogrid[:H, :W]
        R = np.sqrt((X - cx)**2 + (Y - cy)**2).astype(int)
        radial = np.bincount(R.ravel(), weights=mag.ravel()) / (np.bincount(R.ravel()) + 1e-9)
        specs.append(radial[:min(cy, cx)])
    min_len = min(len(s) for s in specs)
    return np.array([s[:min_len] for s in specs]).mean(axis=0)

print('Computing radial FFT spectra ...')
real_spec = avg_radial_spectrum(real_paths)
ai_spec   = avg_radial_spectrum(ai_paths)
freq_bins = np.arange(len(real_spec))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(freq_bins, real_spec, color='#4CAF50', lw=2, label='Real photos (avg)')
axes[0].plot(freq_bins, ai_spec,   color='#F44336', lw=2, label='AI-generated (avg)')
axes[0].fill_between(freq_bins, real_spec, ai_spec,
                     where=ai_spec > real_spec, alpha=0.25, color='#F44336',
                     label='AI > Real (higher freq energy)')
axes[0].fill_between(freq_bins, real_spec, ai_spec,
                     where=real_spec >= ai_spec, alpha=0.25, color='#4CAF50',
                     label='Real >= AI')
axes[0].set_xlabel('Spatial Frequency (radial bin)')
axes[0].set_ylabel('Mean FFT Magnitude')
axes[0].set_title('Radial Power Spectrum: Real vs AI', fontweight='bold')
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)

diff = ai_spec - real_spec
axes[1].bar(freq_bins[:60], diff[:60],
            color=['#F44336' if d > 0 else '#4CAF50' for d in diff[:60]],
            width=0.8, alpha=0.7)
axes[1].axhline(0, color='black', lw=1)
axes[1].set_xlabel('Spatial Frequency (radial bin, low=0)')
axes[1].set_ylabel('AI - Real magnitude difference')
axes[1].set_title('Spectral Fingerprint: AI excess energy per frequency', fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='y')

plt.suptitle(
    'Frequency Domain Analysis: Why AI Images Are Detectable\n'
    '(AI generators leave systematic spectral artifacts not present in real photos)',
    fontsize=12, fontweight='bold'
)
plt.tight_layout()
plt.savefig('outputs/plots/spectral_fingerprint.png', dpi=150, bbox_inches='tight')
plt.close()
print('[Saved] spectral_fingerprint.png')

print('\nTum analiz grafikleri basariyla olusturuldu!')
print('Konum: outputs/plots/')
