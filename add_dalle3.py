"""
DALL-E 3 gorsellerini indir ve AI sinifina ekle.
Kaynak: ehristoforu/dalle-3-images
Hedef: 200 train + 50 val + 50 test = 300 gorsel
"""
import os, sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path
from PIL import Image
from datasets import load_dataset

TRAIN_DIR = Path("data/processed/train/ai")
VAL_DIR   = Path("data/processed/val/ai")
TEST_DIR  = Path("data/processed/test/ai")
for d in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TRAIN_N, VAL_N, TEST_N = 200, 50, 50
TOTAL = TRAIN_N + VAL_N + TEST_N

print(f"DALL-E 3 gorselleri indiriliyor ({TOTAL} adet)...")
ds = load_dataset("ehristoforu/dalle-3-images", split="train", streaming=True)

saved = {"train": 0, "val": 0, "test": 0}
targets = {"train": TRAIN_N, "val": VAL_N, "test": TEST_N}

for sample in ds:
    if all(saved[k] >= targets[k] for k in saved):
        break

    img = sample.get("image")
    if not isinstance(img, Image.Image):
        continue
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.width < 128 or img.height < 128:
        continue

    if saved["train"] < TRAIN_N:
        split, out_dir = "train", TRAIN_DIR
    elif saved["val"] < VAL_N:
        split, out_dir = "val", VAL_DIR
    else:
        split, out_dir = "test", TEST_DIR

    fname = f"dalle3_{saved[split]:05d}.jpg"
    img.save(out_dir / fname, "JPEG", quality=92)
    saved[split] += 1

    done = sum(saved.values())
    if done % 50 == 0 or done == TOTAL:
        print(f"  {done}/{TOTAL}  (train={saved['train']} val={saved['val']} test={saved['test']})")

print("\nIndirme tamamlandi!")
print("\nGuncel veri seti:")
for split in ["train", "val", "test"]:
    for cls in ["ai", "real"]:
        d = Path(f"data/processed/{split}/{cls}")
        n = sum(1 for _ in d.glob("*.*"))
        print(f"  {split}/{cls}: {n}")
