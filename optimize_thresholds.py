"""
3-sinif modelin esiklerini otomatik optimize eder.
  - AI esigi  : FPR<5% kosulunda en yuksek TPR (gercek foto yanlis alarm < %5)
  - Deepfake esigi: AUC'a gore akilli strateji (Youden J veya FPR-limited)
Sonuc: outputs/thresholds.json

Kullanim:
    python optimize_thresholds.py                   # finetuned model (varsayilan)
    python optimize_thresholds.py --model original  # orijinal model
"""
import os, sys, json, argparse
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import roc_curve, auc as sk_auc
from torch.utils.data import DataLoader

from src.config import cfg
from src.dataset import AIDetectionDataset
from src.model import DualBranchDetector
from src.utils import get_device, load_checkpoint

OUT_FILE   = Path("outputs/thresholds.json")
DEVICE     = get_device()

# Checkpoint: komut satirindan belirlenir
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument('--model', choices=['original', 'finetuned'], default='finetuned')
_args, _ = _parser.parse_known_args()
CHECKPOINT = Path(
    "outputs/checkpoints/best_model_finetuned.pth"
    if _args.model == 'finetuned'
    else "outputs/checkpoints/best_model.pth"
)
print(f"[Checkpoint] {CHECKPOINT}  (--model {_args.model})")


# ---------------------------------------------------------------------------
# Threshold helpers
# ---------------------------------------------------------------------------

def youden_threshold(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j = tpr - fpr
    idx = int(np.argmax(j))
    return float(thresholds[idx]), float(tpr[idx]), float(fpr[idx]), float(sk_auc(fpr, tpr))


def fpr_limited_threshold(y_true, y_score, fpr_limit=0.05):
    """En yuksek TPR'i veren esigi sec, FPR < fpr_limit kosulu ile."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    auc_val = float(sk_auc(fpr, tpr))
    candidates = [(t, tp, fp) for fp, tp, t in zip(fpr, tpr, thresholds) if fp <= fpr_limit]
    if candidates:
        best = max(candidates, key=lambda x: x[1])
        return best[0], best[1], fpr_limit, auc_val
    return float(thresholds[-1]), float(tpr[-1]), float(fpr[-1]), auc_val


def smart_threshold(y_true, y_score):
    """
    AUC'a gore strateji:
      AUC < 0.50 => Disabled (threshold=0.90)
      AUC < 0.65 => FPR-limited (FPR<5%)
      AUC >= 0.65 => Youden J
    """
    fpr_arr, tpr_arr, _ = roc_curve(y_true, y_score)
    auc_val = float(sk_auc(fpr_arr, tpr_arr))

    if auc_val < 0.50:
        strategy = f"disabled (AUC={auc_val:.3f}<0.50)"
        return 0.90, 0.0, 0.0, auc_val, strategy

    if auc_val < 0.65:
        strategy = f"FPR-limited (AUC={auc_val:.3f}<0.65 => FPR<5%)"
        thresh, tpr, fpr, auc_val = fpr_limited_threshold(y_true, y_score, fpr_limit=0.05)
        return thresh, tpr, fpr, auc_val, strategy

    strategy = f"Youden J (AUC={auc_val:.3f}>=0.65)"
    thresh, tpr, fpr, auc_val = youden_threshold(y_true, y_score)
    return thresh, tpr, fpr, auc_val, strategy


# ---------------------------------------------------------------------------
# Val seti uzerinde tahmin
# ---------------------------------------------------------------------------

def collect_val_predictions():
    """
    3-sinif modeli val seti uzerinde calistirir.
    Returns:
        all_probs  : np.ndarray [N, num_classes]
        all_labels : np.ndarray [N]
    """
    print("\n[1/1] Val seti uzerinde tahmin toplaniyor...")

    model = DualBranchDetector(freeze_backbone=False).to(DEVICE)
    load_checkpoint(model, str(CHECKPOINT), DEVICE)
    model.eval()

    val_root = Path(cfg.data.data_root) / "val"
    dataset  = AIDetectionDataset(root=str(val_root), split="val")
    loader   = DataLoader(dataset, batch_size=32, shuffle=False,
                          num_workers=0, pin_memory=False)

    from collections import Counter
    label_counts = Counter(s[1] for s in dataset.samples)
    print(f"  Val dagilimi: real={label_counts[0]}  ai={label_counts[1]}  deepfake={label_counts.get(2, 0)}")

    all_probs, all_labels = [], []
    with torch.no_grad():
        for spatial, freq, labels in loader:
            spatial, freq = spatial.to(DEVICE), freq.to(DEVICE)
            probs = F.softmax(model(spatial, freq), dim=1).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.numpy().tolist())

    model.cpu()
    del model
    torch.cuda.empty_cache()

    return np.array(all_probs), np.array(all_labels)


# ---------------------------------------------------------------------------
# Ana akis
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    all_probs, all_labels = collect_val_predictions()

    num_classes = all_probs.shape[1]
    print(f"\n  Model ciktisi: {num_classes}-sinif")

    # ── AI esigi ──────────────────────────────────────────────────────────
    # Pozitif = AI (label==1), skor = probs[:, 1]
    # FPR-limited tercih: gercek fotograflarin yanlis AI olarak isaretlenmesi <5%
    y_true_ai  = (all_labels == 1).astype(int)
    y_score_ai = all_probs[:, 1]

    thresh_ai_j, tpr_ai_j, fpr_ai_j, auc_ai = youden_threshold(y_true_ai, y_score_ai)
    thresh_ai, tpr_ai, _, _                  = fpr_limited_threshold(y_true_ai, y_score_ai, fpr_limit=0.05)

    print(f"\n  AI Esigi:")
    print(f"    AUC          : {auc_ai:.4f}")
    print(f"    Youden J     : esik={thresh_ai_j:.4f}  TPR={tpr_ai_j:.4f}  FPR={fpr_ai_j:.4f}")
    print(f"    FPR<5%       : esik={thresh_ai:.4f}  TPR={tpr_ai:.4f}")
    print(f"    Secilen      : FPR-limited (gercek foto yanlis alarm < %5)")

    # ── Deepfake esigi ────────────────────────────────────────────────────
    if num_classes >= 3 and (all_labels == 2).sum() >= 5:
        y_true_df  = (all_labels == 2).astype(int)
        y_score_df = all_probs[:, 2]

        thresh_df, tpr_df, fpr_df, auc_df, strategy_df = smart_threshold(y_true_df, y_score_df)
        print(f"\n  Deepfake Esigi:")
        print(f"    Strateji     : {strategy_df}")
        print(f"    Esik         : {thresh_df:.4f}  TPR={tpr_df:.4f}  FPR={fpr_df:.4f}")
        print(f"    AUC          : {auc_df:.4f}")
    else:
        thresh_df = 0.40
        auc_df    = 0.0
        print("\n  Deepfake Esigi: Yeterli ornek yok, varsayilan 0.40 kullaniliyor.")

    result = {
        "ai_threshold":       round(float(thresh_ai), 4),
        "deepfake_threshold": round(float(thresh_df), 4),
        "ai_roc_auc":         round(float(auc_ai),    4),
        "deepfake_roc_auc":   round(float(auc_df),    4),
    }

    OUT_FILE.write_text(json.dumps(result, indent=2))

    print("\n" + "=" * 50)
    print("Optimal Esikler:")
    print(f"  AI Dedektoru   : {result['ai_threshold']}  (AUC={result['ai_roc_auc']})")
    print(f"  Deepfake       : {result['deepfake_threshold']}  (AUC={result['deepfake_roc_auc']})")
    print(f"  Kaydedildi     : {OUT_FILE}")
    print("=" * 50)
