"""
Per-prefix confusion matrix: hangi kaynak hangi sinifla karisiyor?
Cikti: prefix_confusion.txt
"""
import os, re, json, sys
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, str(Path(__file__).parent))

from src.model import DualBranchDetector
from src.dataset import get_spatial_transforms, FFTTransform
from src.utils import get_device, load_checkpoint
from src.config import cfg
from PIL import Image

CHECKPOINT = Path("outputs/checkpoints/best_model_finetuned.pth")
THRESH_FILE = Path("outputs/thresholds.json")
TEST_DIR    = Path("data/processed/test")
OUT_FILE    = Path("outputs/prefix_confusion.txt")
BATCH       = 32

device = get_device()
print(f"Device: {device}")

# Thresholds
if THRESH_FILE.exists():
    t = json.loads(THRESH_FILE.read_text())
    AI_THR = float(t.get("ai_threshold", 0.40))
    DF_THR = float(t.get("deepfake_threshold", 0.40))
else:
    AI_THR = DF_THR = 0.40
print(f"Thresholds: AI={AI_THR:.4f}  DF={DF_THR:.4f}")

# Model
model = DualBranchDetector(freeze_backbone=False).to(device)
load_checkpoint(model, str(CHECKPOINT), device)
model.eval()
model.fusion.min_alpha = 0.80

val_tf  = get_spatial_transforms("val")
fft_tf  = FFTTransform(cfg.data.image_size)

CLASS_IDX = {"real": 0, "ai": 1, "deepfake": 2}
CLASS_NAME = {0: "real", 1: "ai", 2: "deepfake"}

# Collect all test images
records = []  # (path, true_cls_idx, prefix)
for cls_name, cls_idx in CLASS_IDX.items():
    d = TEST_DIR / cls_name
    if not d.exists():
        continue
    for f in sorted(d.glob("*.jpg")):
        m = re.match(r"^(.+)_\d+$", f.stem)
        prefix = m.group(1) if m else f.stem
        records.append((f, cls_idx, prefix))

print(f"Total test images: {len(records)}")

# Inference in mini-batches
results = []  # (true_idx, pred_idx, prefix)

def predict_batch(paths):
    spatials, freqs = [], []
    for p in paths:
        img = Image.open(p).convert("RGB")
        spatials.append(val_tf(img))
        freqs.append(fft_tf(img))
    s = torch.stack(spatials).to(device)
    f = torch.stack(freqs).to(device)
    with torch.no_grad():
        logits = model(s, f)
        probs  = F.softmax(logits, dim=1).cpu().numpy()
    preds = []
    for p in probs:
        prob_real, prob_ai, prob_df = float(p[0]), float(p[1]), float(p[2])
        candidates = []
        if prob_df >= DF_THR and prob_df > prob_real:
            candidates.append((prob_df, 2))
        if prob_ai >= AI_THR and prob_ai > prob_real:
            candidates.append((prob_ai, 1))
        if candidates:
            pred = max(candidates, key=lambda x: x[0])[1]
        else:
            pred = 0
        preds.append(pred)
    return preds

batch_paths, batch_true, batch_prefix = [], [], []
total = len(records)
for i, (path, true_idx, prefix) in enumerate(records):
    batch_paths.append(path)
    batch_true.append(true_idx)
    batch_prefix.append(prefix)

    if len(batch_paths) == BATCH or i == total - 1:
        preds = predict_batch(batch_paths)
        for t, pr, pfx in zip(batch_true, preds, batch_prefix):
            results.append((t, pr, pfx))
        batch_paths, batch_true, batch_prefix = [], [], []

    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{total}")

print(f"Inference done. Building confusion matrices...")

# Per-prefix: counts[prefix][(true, pred)] += 1
counts = defaultdict(lambda: defaultdict(int))
true_cls_of = {}  # prefix -> true class
for true_idx, pred_idx, prefix in results:
    counts[prefix][(true_idx, pred_idx)] += 1
    true_cls_of[prefix] = true_idx

# Build report
CLS = ["real", "ai", "deepfake"]

lines = []
lines.append("=" * 72)
lines.append("PER-PREFIX CONFUSION MATRIX")
lines.append(f"Thresholds  AI={AI_THR:.4f}  DF={DF_THR:.4f}   (min_alpha=0.80)")
lines.append("=" * 72)
lines.append(f"{'PREFIX':<20} {'TRUE':<10} {'N':>5}  {'>real':>7} {'>ai':>7} {'>df':>7}  {'Recall':>7}  {'Problem'}")
lines.append("-" * 72)

# Group by true class, then sort by recall asc (worst first)
for cls_name, cls_idx in CLASS_IDX.items():
    prefix_rows = []
    for prefix, pf_counts in counts.items():
        if true_cls_of[prefix] != cls_idx:
            continue
        total_n = sum(pf_counts.values())
        correct = pf_counts.get((cls_idx, cls_idx), 0)
        to_real = sum(v for (t, p), v in pf_counts.items() if t == cls_idx and p == 0)
        to_ai   = sum(v for (t, p), v in pf_counts.items() if t == cls_idx and p == 1)
        to_df   = sum(v for (t, p), v in pf_counts.items() if t == cls_idx and p == 2)
        recall  = correct / total_n if total_n else 0
        errors = {">real": to_real, ">ai": to_ai, ">df": to_df}
        errors[f">{cls_name}"] = 0
        worst_dest = max(errors, key=errors.get)
        worst_n    = errors[worst_dest]
        problem = f"{worst_dest} ({worst_n})" if worst_n > 0 else "OK"
        prefix_rows.append((prefix, total_n, to_real, to_ai, to_df, recall, problem))

    prefix_rows.sort(key=lambda x: x[5])  # sort by recall asc
    lines.append(f"\n--- TRUE CLASS: {cls_name.upper()} ---")
    for row in prefix_rows:
        prefix, n, tr, ta, td, recall, problem = row
        lines.append(
            f"{prefix:<20} {cls_name:<10} {n:>5}  {tr:>7} {ta:>7} {td:>7}  {recall*100:>6.1f}%  {problem}"
        )

# Overall accuracy
total_n  = len(results)
correct  = sum(1 for t, p, _ in results if t == p)
lines.append("\n" + "=" * 72)
lines.append(f"Overall accuracy: {correct}/{total_n} = {correct/total_n*100:.2f}%")

text = "\n".join(lines)
print(text)
OUT_FILE.parent.mkdir(exist_ok=True)
OUT_FILE.write_text(text, encoding="utf-8")
print(f"\nSaved → {OUT_FILE}")
