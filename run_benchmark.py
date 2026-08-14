"""
Test seti benchmark: per-class accuracy, precision, recall, F1, confusion matrix.
Sonuçlar outputs/benchmark.json dosyasına kaydedilir.

Kullanım:
    python run_benchmark.py                    # finetuned model (varsayilan)
    python run_benchmark.py --model original   # orijinal model
"""
import os, sys, json, time, argparse
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ── proje kök dizini ──────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.dataset import AIDetectionDataset
from src.model   import DualBranchDetector
from src.utils   import get_device

TEST_DIR     = ROOT / "data/processed/test"
WILD_DIR     = ROOT / "data/wild_test"
OUTPUT_JSON  = ROOT / "outputs/benchmark.json"
BATCH_SIZE   = 32
CLASS_NAMES  = ["real", "ai", "deepfake"]

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument('--model', choices=['original', 'finetuned'], default='finetuned')
_args, _ = _parser.parse_known_args()
CHECKPOINT = ROOT / (
    "outputs/checkpoints/best_model_finetuned.pth"
    if _args.model == 'finetuned'
    else "outputs/checkpoints/best_model.pth"
)

# ── model yükle ───────────────────────────────────────────────────────────────
THRESHOLDS_FILE = ROOT / "outputs/thresholds.json"

def load_model(device):
    print("[1/4] Model yukleniyor...")
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)

    model = DualBranchDetector(freeze_backbone=False, num_classes=3)
    # checkpoint uses 'state_dict' key
    state = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"   UYARI: {len(missing)} eksik katman — checkpoint uyumsuz olabilir")
    model.to(device).eval()

    # Thresholds: prefer thresholds.json, then checkpoint, then defaults
    ai_thr, df_thr = 0.40, 0.40
    if THRESHOLDS_FILE.exists():
        with open(THRESHOLDS_FILE) as f:
            thr = json.load(f)
        ai_thr = float(thr.get("ai_threshold", 0.40))
        df_thr = float(thr.get("deepfake_threshold", 0.40))
    else:
        ai_thr = float(ckpt.get("ai_threshold", 0.40))
        df_thr = float(ckpt.get("deepfake_threshold", 0.40))

    T_real = float(ckpt.get("temperature_real",     ckpt.get("temperature", 1.0)))
    T_ai   = float(ckpt.get("temperature_ai",       ckpt.get("temperature", 1.0)))
    T_df   = float(ckpt.get("temperature_deepfake", ckpt.get("temperature", 1.0)))

    print(f"   Epoch={ckpt.get('epoch','?')}  Stage={ckpt.get('stage','?')}")
    print(f"   Val metrics: {ckpt.get('metrics', {})}")
    print(f"   AI thr={ai_thr:.4f}  DF thr={df_thr:.4f}  T=[{T_real:.3f},{T_ai:.3f},{T_df:.3f}]")
    return model, ai_thr, df_thr, T_real, T_ai, T_df


@torch.no_grad()
def run_inference(model, loader, device, ai_thr, df_thr, T_real, T_ai, T_df):
    print("[2/4] Inference çalışıyor...")
    temps = torch.tensor([T_real, T_ai, T_df], device=device)

    y_true, y_pred_thresh, y_pred_argmax, y_prob_all = [], [], [], []
    t0 = time.time()

    for i, (spatial, freq, labels) in enumerate(loader):
        spatial = spatial.to(device, non_blocking=True)
        freq    = freq.to(device,    non_blocking=True)

        logits = model(spatial, freq)
        scaled = logits / temps
        probs  = F.softmax(scaled, dim=1).cpu().numpy()

        for p in probs:
            # Threshold-based decision (same as app.py)
            if p[2] >= df_thr:
                pred_thr = 2
            elif p[1] >= ai_thr:
                pred_thr = 1
            else:
                pred_thr = 0
            y_pred_thresh.append(pred_thr)

        y_pred_argmax.extend(probs.argmax(axis=1).tolist())
        y_true.extend(labels.numpy().tolist())
        y_prob_all.append(probs)

        if (i + 1) % 20 == 0:
            elapsed = time.time() - t0
            done = (i + 1) * BATCH_SIZE
            total = len(loader.dataset)
            print(f"   {done}/{total}  ({elapsed:.1f}s)")

    return (
        np.array(y_true),
        np.array(y_pred_thresh),
        np.array(y_pred_argmax),
        np.concatenate(y_prob_all, axis=0),
    )


def compute_all_metrics(y_true, y_pred, y_prob, label="threshold"):
    acc = accuracy_score(y_true, y_pred)
    cm  = confusion_matrix(y_true, y_pred, labels=[0,1,2])

    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "precision": float(precision_score(y_true, y_pred, labels=[i], average="micro", zero_division=0)),
            "recall":    float(recall_score(   y_true, y_pred, labels=[i], average="micro", zero_division=0)),
            "f1":        float(f1_score(       y_true, y_pred, labels=[i], average="micro", zero_division=0)),
            "count":     int((y_true == i).sum()),
        }

    return {
        "accuracy":         float(acc),
        "f1_macro":         float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro":  float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro":     float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class":        per_class,
        "confusion_matrix": cm.tolist(),
        "decision_method":  label,
    }


@torch.no_grad()
def run_wild_eval(model, device, ai_thr, df_thr, T_real, T_ai, T_df):
    """Wild/OOD test seti uzerinde degerlendirme (data/wild_test/)."""
    from PIL import Image as PILImage
    from src.dataset import get_spatial_transforms, FFTTransform

    if not WILD_DIR.exists():
        return None

    val_tf  = get_spatial_transforms('val')
    fft_tf  = FFTTransform(224)
    temps   = torch.tensor([T_real, T_ai, T_df], device=device)

    samples = []
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = WILD_DIR / cls_name
        if not cls_dir.exists():
            continue
        for ext in ('*.jpg', '*.jpeg', '*.png', '*.webp'):
            for f in cls_dir.glob(ext):
                samples.append((f, cls_idx))

    if not samples:
        return None

    y_true, y_pred = [], []
    for path, label in samples:
        try:
            img = PILImage.open(path).convert('RGB')
        except Exception:
            img = PILImage.new('RGB', (224, 224), (128, 128, 128))
        spatial = val_tf(img).unsqueeze(0).to(device)
        freq    = fft_tf(img).unsqueeze(0).to(device)
        logits  = model(spatial, freq)
        probs   = F.softmax(logits / temps, dim=1).cpu().numpy()[0]
        if probs[2] >= df_thr:
            pred = 2
        elif probs[1] >= ai_thr:
            pred = 1
        else:
            pred = 0
        y_true.append(label)
        y_pred.append(pred)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        if (y_true == i).sum() == 0:
            continue
        per_class[name] = {
            "precision": float(precision_score(y_true, y_pred, labels=[i], average="micro", zero_division=0)),
            "recall":    float(recall_score(   y_true, y_pred, labels=[i], average="micro", zero_division=0)),
            "f1":        float(f1_score(       y_true, y_pred, labels=[i], average="micro", zero_division=0)),
            "count":     int((y_true == i).sum()),
        }

    return {
        "accuracy":         float(accuracy_score(y_true, y_pred)),
        "f1_macro":         float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        "precision_macro":  float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        "recall_macro":     float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        "per_class":        per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0,1,2]).tolist(),
        "total_samples":    int(len(y_true)),
    }


def main():
    device = get_device()
    print(f"Device: {device}")

    model, ai_thr, df_thr, T_real, T_ai, T_df = load_model(device)

    print("[1b/4] Test dataset yükleniyor...")
    test_ds = AIDetectionDataset(str(TEST_DIR), split="test")
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=2,
        pin_memory=(str(device) != "cpu"),
    )
    print(f"   Test seti: {len(test_ds)} görsel")

    y_true, y_pred_thr, y_pred_am, y_prob = run_inference(
        model, test_loader, device, ai_thr, df_thr, T_real, T_ai, T_df
    )

    print("[3/4] Metrikler hesaplanıyor...")
    metrics_thr = compute_all_metrics(y_true, y_pred_thr, y_prob, "threshold")
    metrics_am  = compute_all_metrics(y_true, y_pred_am,  y_prob, "argmax")

    print("\n-- Threshold-based --")
    print(f"  Accuracy : {metrics_thr['accuracy']:.4f}")
    print(f"  F1 Macro : {metrics_thr['f1_macro']:.4f}")
    for name, m in metrics_thr["per_class"].items():
        print(f"  {name:10s}: P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}  n={m['count']}")

    print("\n-- Argmax-based --")
    print(f"  Accuracy : {metrics_am['accuracy']:.4f}")
    print(f"  F1 Macro : {metrics_am['f1_macro']:.4f}")

    report = classification_report(y_true, y_pred_thr, target_names=CLASS_NAMES, zero_division=0)
    print("\nDetailed Report (threshold):")
    print(report)

    # Wild / OOD test
    print("\n[3b/4] Wild/OOD test seti degerlendiriliyor...")
    wild_results = run_wild_eval(model, device, ai_thr, df_thr, T_real, T_ai, T_df)
    if wild_results:
        print(f"   Wild accuracy : {wild_results['accuracy']:.4f}")
        print(f"   Wild F1 Macro : {wild_results['f1_macro']:.4f}")
        print(f"   Wild ornekler : {wild_results['total_samples']}")
    else:
        print("   Wild test seti bulunamadi (data/wild_test/ yok).")

    output = {
        "checkpoint":   str(CHECKPOINT),
        "model":        _args.model,
        "test_dir":     str(TEST_DIR),
        "total_samples": int(len(y_true)),
        "class_names":  CLASS_NAMES,
        "thresholds":   {"ai": ai_thr, "deepfake": df_thr},
        "temperatures": {"real": T_real, "ai": T_ai, "deepfake": T_df},
        "threshold_based": metrics_thr,
        "argmax_based":    metrics_am,
        "per_class_counts": {
            name: int((y_true == i).sum()) for i, name in enumerate(CLASS_NAMES)
        },
    }
    if wild_results:
        output["wild_test"] = wild_results

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n[4/4] Kaydedildi: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
