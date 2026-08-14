"""
Deepfake ve ProGAN gorsellerini indir.
  - DeepFake/FaceSwap: saakshigupta/deepfake-detection-dataset (label=1, daha genis stream)
  - ProGAN (ek GAN): 34data/140k-real-fake-faces-fake (bytes format)

python add_deepfake_progan.py
"""
import os, sys, io
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path
from PIL import Image
from datasets import load_dataset

TRAIN_DIR = Path("data/processed/train/ai")
VAL_DIR   = Path("data/processed/val/ai")
TEST_DIR  = Path("data/processed/test/ai")


def save_images(ds_iter, prefix, train_n, val_n, test_n,
                filter_fn=None, img_key="image", bytes_mode=False,
                max_scan=None):
    saved = {"train": 0, "val": 0, "test": 0}
    targets = {"train": train_n, "val": val_n, "test": test_n}
    total = train_n + val_n + test_n
    scanned = 0

    for sample in ds_iter:
        if all(saved[k] >= targets[k] for k in saved):
            break
        if max_scan and scanned >= max_scan:
            print(f"  [{prefix}] max_scan={max_scan} doldu, {sum(saved.values())}/{total} kaydedildi")
            break
        scanned += 1

        if filter_fn and not filter_fn(sample):
            continue

        raw = sample.get(img_key)
        if raw is None:
            continue

        try:
            if bytes_mode and isinstance(raw, (bytes, bytearray)):
                img = Image.open(io.BytesIO(raw))
            elif isinstance(raw, Image.Image):
                img = raw
            else:
                continue
        except Exception:
            continue

        if img.mode != "RGB":
            img = img.convert("RGB")
        if img.width < 128 or img.height < 128:
            continue

        if saved["train"] < train_n:
            split, out_dir = "train", TRAIN_DIR
        elif saved["val"] < val_n:
            split, out_dir = "val", VAL_DIR
        else:
            split, out_dir = "test", TEST_DIR

        fname = f"{prefix}_{saved[split]:05d}.jpg"
        img.save(out_dir / fname, "JPEG", quality=92)
        saved[split] += 1

        done = sum(saved.values())
        if done % 50 == 0 or done == total:
            print(f"  [{prefix}] {done}/{total}  "
                  f"(train={saved['train']} val={saved['val']} test={saved['test']})")

    return saved


# ── 1. DeepFake / FaceSwap (200+50+50=300) ────────────────────────────────
print("[1/2] DeepFake/FaceSwap indiriliyor (300 adet, genis tarama)...")
ds_df = load_dataset(
    "saakshigupta/deepfake-detection-dataset",
    split="train",
    streaming=True,
)
r1 = save_images(
    ds_df, prefix="deepfake2",
    train_n=188, val_n=38, test_n=38,   # net 264 hedef (mevcut 12 dahil -> 276 olacak)
    filter_fn=lambda s: s.get("label") == 1,
    img_key="image",
    max_scan=80000,
)

# ── 2. ProGAN (ek GAN cesidi, 200+50+50=300) ─────────────────────────────
print("\n[2/2] ProGAN fake yuzler indiriliyor (300 adet)...")
ds_progan = load_dataset(
    "34data/140k-real-fake-faces-fake",
    split="train",
    streaming=True,
)
r2 = save_images(
    ds_progan, prefix="progan",
    train_n=200, val_n=50, test_n=50,
    img_key="image",
    bytes_mode=True,
    max_scan=5000,
)

# ── Ozet ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("Indirme tamamlandi! Guncel veri seti ozeti:")
for split in ["train", "val", "test"]:
    for cls in ["ai", "real"]:
        d = Path(f"data/processed/{split}/{cls}")
        n = len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png")))
        print(f"  {split}/{cls:4s}: {n:4d}")
print("=" * 55)
