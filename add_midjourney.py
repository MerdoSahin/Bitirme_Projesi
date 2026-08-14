"""
Midjourney gorsellerini indir, mevcut veri setine ekle, modeli yeniden egit.
python add_midjourney.py
"""
import os, sys, io, random
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path
from PIL import Image
from datasets import load_dataset

# ── Hedef sayilar ──────────────────────────────────────────
TRAIN_N = 200
VAL_N   = 50
TEST_N  = 50
TOTAL   = TRAIN_N + VAL_N + TEST_N   # 300

TRAIN_DIR = Path("data/processed/train/ai")
VAL_DIR   = Path("data/processed/val/ai")
TEST_DIR  = Path("data/processed/test/ai")

for d in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print(f"Midjourney gorselleri indiriliyor ({TOTAL} adet)...")

ds = load_dataset(
    "ehristoforu/midjourney-images",
    split="train",
    streaming=True,
)

saved = {"train": 0, "val": 0, "test": 0}
targets = {"train": TRAIN_N, "val": VAL_N, "test": TEST_N}

for i, sample in enumerate(ds):
    if all(saved[k] >= targets[k] for k in saved):
        break

    img = sample["image"]
    if not isinstance(img, Image.Image):
        continue
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Cok kucuk gorselleri atla
    if img.width < 128 or img.height < 128:
        continue

    # Hangi bolume yazilacak?
    if saved["train"] < TRAIN_N:
        split, out_dir = "train", TRAIN_DIR
    elif saved["val"] < VAL_N:
        split, out_dir = "val", VAL_DIR
    else:
        split, out_dir = "test", TEST_DIR

    fname = f"midjourney_{saved[split]:05d}.jpg"
    img.save(out_dir / fname, "JPEG", quality=92)
    saved[split] += 1

    done = sum(saved.values())
    if done % 25 == 0:
        print(f"  {done}/{TOTAL} kaydedildi  "
              f"(train={saved['train']} val={saved['val']} test={saved['test']})")

print(f"\nIndirme tamamlandi!")
for split, d in [("train", TRAIN_DIR), ("val", VAL_DIR), ("test", TEST_DIR)]:
    total = len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png")))
    print(f"  {split}/ai: {total} gorsel")

# ── Veri seti ozeti ────────────────────────────────────────
print("\nTum veri seti ozeti:")
for split in ["train", "val", "test"]:
    for cls in ["ai", "real"]:
        d = Path(f"data/processed/{split}/{cls}")
        n = len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png")))
        print(f"  {split}/{cls}: {n}")
