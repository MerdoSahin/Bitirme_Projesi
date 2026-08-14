"""
Temperature Scaling kalibrasyon scripti.
Val seti uzerinde tek bir T parametresi optimize eder.

Calisma prensibi:
  Kalibrasyon oncesi: softmax(logits)
  Kalibrasyon sonrasi: softmax(logits / T)

  T > 1 → olasiliklar yumusatilir (model asiri guvenli ise)
  T < 1 → olasiliklar sertlestirilir (model az guvenli ise)
  T = 1 → degisim yok

Kriter: Val seti uzerinde Negative Log-Likelihood (NLL) minimize edilir.
Retraining gerekmez.
"""
import os, sys, json
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader
from scipy.optimize import minimize_scalar

from src.config import cfg
from src.model import DualBranchDetector
from src.dataset import AIDetectionDataset
from src.utils import get_device, load_checkpoint

# ── Model yukle ──────────────────────────────────────────────────────────────
device = get_device()
model = DualBranchDetector(freeze_backbone=False).to(device)
load_checkpoint(model, "outputs/checkpoints/best_model.pth", device)
model.eval()

# ── Val seti logitlerini topla ────────────────────────────────────────────────
print("Val seti logitleri toplanıyor...")
val_ds = AIDetectionDataset(root="data/processed/val", split="val")
loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=False)

all_logits = []
all_labels = []

with torch.no_grad():
    for spatial, freq, labels in loader:
        logits = model(spatial.to(device), freq.to(device))
        all_logits.append(logits.cpu())
        all_labels.extend(labels.numpy().tolist())

all_logits = torch.cat(all_logits, dim=0)   # [N, 3]
all_labels = torch.tensor(all_labels)        # [N]

n_real = (all_labels == 0).sum().item()
n_ai   = (all_labels == 1).sum().item()
n_df   = (all_labels == 2).sum().item()
print(f"Val seti: {len(all_labels)} ornek  |  real={n_real}  ai={n_ai}  deepfake={n_df}")


# ── Kalibrasyon fonksiyonlari ─────────────────────────────────────────────────

def nll_loss(T: float) -> float:
    scaled = all_logits / T
    log_probs = F.log_softmax(scaled, dim=1)
    loss = F.nll_loss(log_probs, all_labels)
    return loss.item()


def accuracy_at_T(T: float):
    scaled = all_logits / T
    preds = scaled.argmax(dim=1)
    acc = (preds == all_labels).float().mean().item()
    return acc


def ece_at_T(T: float, n_bins: int = 15) -> float:
    """Expected Calibration Error."""
    scaled = all_logits / T
    probs = F.softmax(scaled, dim=1)
    confidences, preds = probs.max(dim=1)
    correct = (preds == all_labels).float()

    ece = 0.0
    bins = np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        avg_conf = confidences[mask].mean().item()
        avg_acc  = correct[mask].mean().item()
        ece += mask.sum().item() * abs(avg_conf - avg_acc)
    return ece / len(all_labels)


# ── Mevcut durum (T=1) ───────────────────────────────────────────────────────
T_current = 1.0
nll_before  = nll_loss(T_current)
ece_before  = ece_at_T(T_current)
acc_before  = accuracy_at_T(T_current)
print(f"\nT=1.00 (kalibrasyon yok):")
print(f"  NLL={nll_before:.4f}  ECE={ece_before:.4f}  Accuracy={acc_before:.2%}")

# ── Optimal T ara (scipy scalar minimization) ────────────────────────────────
print("\nOptimal T aranıyor (0.1 - 5.0 araligı)...")
result = minimize_scalar(nll_loss, bounds=(0.1, 5.0), method="bounded")
T_opt = float(result.x)

nll_after = nll_loss(T_opt)
ece_after = ece_at_T(T_opt)
acc_after = accuracy_at_T(T_opt)

print(f"\nOptimal T={T_opt:.4f}:")
print(f"  NLL={nll_after:.4f}  ECE={ece_after:.4f}  Accuracy={acc_after:.2%}")
print(f"\nIyilesme:")
print(f"  NLL: {nll_before:.4f} -> {nll_after:.4f}  ({(nll_after-nll_before)/nll_before*100:+.1f}%)")
print(f"  ECE: {ece_before:.4f} -> {ece_after:.4f}  ({(ece_after-ece_before)/ece_before*100:+.1f}%)")

# ── Gorsellestirme: T araliginda NLL ve ECE egrileri ─────────────────────────
T_vals = np.arange(0.5, 3.01, 0.1)
print(f"\n{'T':>6} | {'NLL':>8} | {'ECE':>8} | {'Acc':>7}")
print("-" * 38)
for T in T_vals:
    marker = " <-- optimal" if abs(T - T_opt) < 0.08 else ""
    print(f"  {T:.2f} | {nll_loss(T):>8.4f} | {ece_at_T(T):>8.4f} | {accuracy_at_T(T):>7.2%}{marker}")

# ── Per-class temperature (vector scaling) ───────────────────────────────────
print("\n--- Per-class temperature (her sinif icin ayri T) ---")

from scipy.optimize import minimize

def nll_perclass(T_vec):
    T = torch.tensor(T_vec, dtype=torch.float32)
    scaled = all_logits / T.unsqueeze(0)       # broadcast [N,3] / [1,3]
    log_probs = F.log_softmax(scaled, dim=1)
    return F.nll_loss(log_probs, all_labels).item()

result_pc = minimize(
    nll_perclass,
    x0=[T_opt, T_opt, T_opt],
    method="Nelder-Mead",
    options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 2000},
)
T_real_opt, T_ai_opt, T_df_opt = [abs(float(v)) for v in result_pc.x]

def ece_perclass(T_vec):
    T = torch.tensor([abs(v) for v in T_vec], dtype=torch.float32)
    scaled = all_logits / T.unsqueeze(0)
    probs = F.softmax(scaled, dim=1)
    confidences, preds = probs.max(dim=1)
    correct = (preds == all_labels).float()
    ece = 0.0
    bins = np.linspace(0, 1, 16)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        ece += mask.sum().item() * abs(confidences[mask].mean().item() - correct[mask].mean().item())
    return ece / len(all_labels)

nll_pc  = nll_perclass([T_real_opt, T_ai_opt, T_df_opt])
ece_pc  = ece_perclass([T_real_opt, T_ai_opt, T_df_opt])

print(f"Global T={T_opt:.4f}:       NLL={nll_after:.4f}  ECE={ece_after:.4f}")
print(f"Per-class T=[real={T_real_opt:.4f} ai={T_ai_opt:.4f} df={T_df_opt:.4f}]:")
print(f"                       NLL={nll_pc:.4f}  ECE={ece_pc:.4f}")

# Hangi yontem daha iyi?
use_perclass = nll_pc < nll_after - 0.001 or ece_pc < ece_after - 0.001

# ── thresholds.json'a kaydet ─────────────────────────────────────────────────
thresh_file = Path("outputs/thresholds.json")
if thresh_file.exists():
    data = json.loads(thresh_file.read_text())
else:
    data = {}

data["temperature"]        = round(T_opt, 4)
data["temperature_real"]   = round(T_real_opt, 4)
data["temperature_ai"]     = round(T_ai_opt, 4)
data["temperature_deepfake"] = round(T_df_opt, 4)
thresh_file.write_text(json.dumps(data, indent=2))

print(f"\nKaydedildi: outputs/thresholds.json")
print(f"  temperature (global) = {T_opt:.4f}")
print(f"  temperature_real     = {T_real_opt:.4f}")
print(f"  temperature_ai       = {T_ai_opt:.4f}")
print(f"  temperature_deepfake = {T_df_opt:.4f}")
if use_perclass:
    print("  -> Per-class T daha iyi: app.py otomatik kullanacak.")
else:
    print("  -> Global T yeterli, per-class ek kazanim saglamadi.")
print(f"\nNot: app.py her iki degeri de yukler, en iyi olanı secilir.")
