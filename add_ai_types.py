"""
Ekstra AI gorsel turleri indir:
  - DeepFake/FaceSwap  (saakshigupta/deepfake-detection-dataset, label=1)
  - FLUX diffusion     (bitmind/celeb-a-hq___FLUX.1-dev_training_faces)
  - SDXL diffusion     (bitmind/ffhq-256___stable-diffusion-xl-base-1.0_training_faces)

Kullanim: python add_ai_types.py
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


def download_split(ds_iter, prefix: str, train_n: int, val_n: int, test_n: int,
                   filter_fn=None, img_key: str = "image"):
    """
    ds_iter  : streaming HF dataset iterator
    prefix   : filename prefix (e.g. 'deepfake', 'flux', 'sdxl')
    filter_fn: optional callable(sample)->bool, True = keep
    img_key  : dataset column that holds the PIL image
    """
    saved = {"train": 0, "val": 0, "test": 0}
    targets = {"train": train_n, "val": val_n, "test": test_n}
    total = train_n + val_n + test_n

    for sample in ds_iter:
        if all(saved[k] >= targets[k] for k in saved):
            break

        if filter_fn and not filter_fn(sample):
            continue

        img = sample.get(img_key)
        if not isinstance(img, Image.Image):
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


# ── 1. DeepFake / FaceSwap ─────────────────────────────────────────────────
print("\n[1/3] DeepFake/FaceSwap gorselleri indiriliyor (300 adet)...")
ds_deepfake = load_dataset(
    "saakshigupta/deepfake-detection-dataset",
    split="train",
    streaming=True,
)
download_split(
    ds_deepfake,
    prefix="deepfake",
    train_n=200, val_n=50, test_n=50,
    filter_fn=lambda s: s.get("label") == 1,   # label=1 → fake
    img_key="image",
)

# ── 2. FLUX diffusion faces ────────────────────────────────────────────────
print("\n[2/3] FLUX-generated yuzler indiriliyor (200 adet)...")
ds_flux = load_dataset(
    "bitmind/celeb-a-hq___FLUX.1-dev_training_faces",
    split="train",
    streaming=True,
)
download_split(
    ds_flux,
    prefix="flux",
    train_n=140, val_n=30, test_n=30,
    img_key="image",
)

# ── 3. SDXL diffusion faces ────────────────────────────────────────────────
print("\n[3/3] SDXL-generated yuzler indiriliyor (200 adet)...")
ds_sdxl = load_dataset(
    "bitmind/ffhq-256___stable-diffusion-xl-base-1.0_training_faces",
    "base_transforms",
    split="train",
    streaming=True,
)
download_split(
    ds_sdxl,
    prefix="sdxl",
    train_n=140, val_n=30, test_n=30,
    img_key="image",
)

# ── Ozet ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("Indirme tamamlandi! Guncel veri seti:")
for split in ["train", "val", "test"]:
    for cls in ["ai", "real"]:
        d = Path(f"data/processed/{split}/{cls}")
        n = len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png")))
        bar = "AI " if cls == "ai" else "Real"
        print(f"  {split}/{cls:4s}: {n:4d} gorsel")
print("=" * 50)
