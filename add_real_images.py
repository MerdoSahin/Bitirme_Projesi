"""
Gercek fotograf sayisini artir — sinif dengesizligini gider.
  - FFHQ-256 gercek yuzler    (bitmind/ffhq-256_training_untransformed_faces)
  - CelebA-HQ gercek yuzler   (bitmind/celeb-a-hq_training_untransformed_faces)

Hedef: train/real ~1300 (mevcut 350 + 950 yeni)
       val/real  ~225  (mevcut  75 + 150 yeni)
       test/real ~225  (mevcut  75 + 150 yeni)

Kullanim: python add_real_images.py
"""
import os, sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path
from PIL import Image
from datasets import load_dataset

TRAIN_DIR = Path("data/processed/train/real")
VAL_DIR   = Path("data/processed/val/real")
TEST_DIR  = Path("data/processed/test/real")
for d in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def save_real(ds_iter, prefix, train_n, val_n, test_n, max_scan=50000):
    saved   = {"train": 0, "val": 0, "test": 0}
    targets = {"train": train_n, "val": val_n, "test": test_n}
    total   = train_n + val_n + test_n
    scanned = 0

    for sample in ds_iter:
        if all(saved[k] >= targets[k] for k in saved):
            break
        if scanned >= max_scan:
            print(f"  [{prefix}] max_scan asildi, {sum(saved.values())}/{total}")
            break
        scanned += 1

        img = sample.get("image")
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

        img.save(out_dir / f"{prefix}_{saved[split]:05d}.jpg", "JPEG", quality=92)
        saved[split] += 1

        done = sum(saved.values())
        if done % 100 == 0 or done == total:
            print(f"  [{prefix}] {done}/{total}  "
                  f"(train={saved['train']} val={saved['val']} test={saved['test']})")

    print(f"  [{prefix}] Tamamlandi: {sum(saved.values())}/{total}")
    return saved


# ── 1. FFHQ-256 gercek yuzler ─────────────────────────────────────────────
print("[1/2] FFHQ-256 gercek yuzler indiriliyor (600+100+100=800)...")
save_real(
    load_dataset("bitmind/ffhq-256_training_untransformed_faces",
                 split="train", streaming=True),
    prefix="ffhq_real",
    train_n=600, val_n=100, test_n=100,
)

# ── 2. CelebA-HQ gercek yuzler ────────────────────────────────────────────
print("\n[2/2] CelebA-HQ gercek yuzler indiriliyor (350+75+75=500)...")
save_real(
    load_dataset("bitmind/celeb-a-hq_training_untransformed_faces",
                 split="train", streaming=True),
    prefix="celeba_real",
    train_n=350, val_n=75, test_n=75,
)

# ── Ozet ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("Indirme tamamlandi! Guncel veri seti:")
for split in ["train", "val", "test"]:
    for cls in ["ai", "real"]:
        d = Path(f"data/processed/{split}/{cls}")
        n = sum(1 for _ in d.glob("*.*"))
        print(f"  {split}/{cls}: {n}")

print("\nReal gorsel dagilimi (train):")
from collections import Counter
prefixes = Counter()
for f in TRAIN_DIR.glob("*.jpg"):
    prefix = f.stem.rsplit("_", 1)[0]
    prefixes[prefix] += 1
for p, c in sorted(prefixes.items(), key=lambda x: -x[1]):
    print(f"  {p:25s}: {c}")

print("\nAI:Real orani (train):")
n_ai   = sum(1 for _ in Path("data/processed/train/ai").glob("*.*"))
n_real = sum(1 for _ in Path("data/processed/train/real").glob("*.*"))
print(f"  AI={n_ai}  Real={n_real}  Oran={n_ai/n_real:.2f}:1")
print("=" * 55)
