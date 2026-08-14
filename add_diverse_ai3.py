"""
Yeni AI uretici turleri ekle:
  - Ideogram        (bitmind/ideogram-27k)                    - farkli mimari, guzel tipografi
  - PixArt-Alpha    (PixArt-alpha/PixArt-Eval-30K)            - Diffusion Transformer (DiT)
  - FLUX.1-dev FFHQ (bitmind/ffhq-256___FLUX.1-dev_training_faces) - FFHQ bazli FLUX (celeb'den farkli)

Kullanim: python add_diverse_ai3.py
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


def save_images(ds_iter, prefix, train_n, val_n, test_n,
                img_key="image", max_scan=80000):
    saved   = {"train": 0, "val": 0, "test": 0}
    targets = {"train": train_n, "val": val_n, "test": test_n}
    total   = train_n + val_n + test_n
    scanned = 0

    dirs = {"train": TRAIN_DIR, "val": VAL_DIR, "test": TEST_DIR}

    for sample in ds_iter:
        if all(saved[k] >= targets[k] for k in saved):
            break
        if scanned >= max_scan:
            print(f"  [{prefix}] max_scan asildi, {sum(saved.values())}/{total} kaydedildi")
            break
        scanned += 1

        raw = sample.get(img_key)
        if raw is None:
            continue
        try:
            if isinstance(raw, (bytes, bytearray)):
                import io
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
            split = "train"
        elif saved["val"] < val_n:
            split = "val"
        else:
            split = "test"

        img.save(dirs[split] / f"{prefix}_{saved[split]:05d}.jpg", "JPEG", quality=92)
        saved[split] += 1

        done = sum(saved.values())
        if done % 50 == 0 or done == total:
            print(f"  [{prefix}] {done}/{total}  "
                  f"(train={saved['train']} val={saved['val']} test={saved['test']})")

    print(f"  [{prefix}] Tamamlandi: {sum(saved.values())}/{total}")
    return saved


# ── 1. Ideogram (farkli mimari, tipografi odakli AI) ──────────────────────────
print("[1/3] Ideogram indiriliyor (250+70+70=390 gorsel)...")
try:
    ds = load_dataset("bitmind/ideogram-27k", split="train", streaming=True)
    save_images(ds, "ideogram", train_n=250, val_n=70, test_n=70, img_key="image")
except Exception as e:
    print(f"  [HATA] ideogram: {e}")

# ── 2. PixArt-Alpha — Diffusion Transformer (DiT mimarisi) ────────────────────
print("\n[2/3] PixArt-Alpha (DiT) indiriliyor (250+70+70=390 gorsel)...")
try:
    ds = load_dataset("PixArt-alpha/PixArt-Eval-30K", split="train", streaming=True)
    save_images(ds, "pixart", train_n=250, val_n=70, test_n=70, img_key="png")
except Exception as e:
    print(f"  [HATA] pixart: {e}")

# ── 3. FLUX.1-dev (FFHQ tabanli — celeb FLUX'tan farkli yuzler) ───────────────
print("\n[3/3] FLUX.1-dev FFHQ indiriliyor (200+60+60=320 gorsel)...")
try:
    ds = load_dataset("bitmind/ffhq-256___FLUX.1-dev_training_faces",
                      split="train", streaming=True)
    save_images(ds, "flux_ffhq", train_n=200, val_n=60, test_n=60, img_key="image")
except Exception as e:
    print(f"  [HATA] flux_ffhq: {e}")

# ── Ozet ───────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("AI ekleme tamamlandi! Guncel AI veri seti:")
for split in ["train", "val", "test"]:
    d = Path(f"data/processed/{split}/ai")
    n = sum(1 for _ in d.glob("*.*"))
    print(f"  {split}/ai: {n}")

print("\nAI gorsel turu dagilimi (train):")
from collections import Counter
prefixes = Counter()
for f in TRAIN_DIR.glob("*.jpg"):
    prefix = f.stem.rsplit("_", 1)[0]
    prefixes[prefix] += 1
for p, c in sorted(prefixes.items(), key=lambda x: -x[1]):
    print(f"  {p:25s}: {c}")
print("=" * 60)
