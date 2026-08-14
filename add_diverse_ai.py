"""
Cok cesitli AI gorsel turleri indir:
  - RealVisXL      (bitmind/bm-realvisxl)      - fotorealistik SDXL varyanti
  - Mobius         (bitmind/bm-mobius)          - fotorealistik diffusion
  - DiffFace-LDM   (bitmind/DiffFace-LDM)       - transformer tabanli LDM
  - DALL-E 2       (SDbiaseval/dalle2-faces)    - DALL-E 2 yuzler
  - DALL-E 3 ek    (ehristoforu/dalle-3-images) - 200 gorsel daha

Kullanim: python add_diverse_ai.py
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
for d in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def save_images(ds_iter, prefix, train_n, val_n, test_n,
                img_key="image", bytes_mode=False, filter_fn=None, max_scan=50000):
    saved   = {"train": 0, "val": 0, "test": 0}
    targets = {"train": train_n, "val": val_n, "test": test_n}
    total   = train_n + val_n + test_n
    scanned = 0

    for sample in ds_iter:
        if all(saved[k] >= targets[k] for k in saved):
            break
        if scanned >= max_scan:
            print(f"  [{prefix}] max_scan asildi, {sum(saved.values())}/{total} kaydedildi")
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

        img.save(out_dir / f"{prefix}_{saved[split]:05d}.jpg", "JPEG", quality=92)
        saved[split] += 1

        done = sum(saved.values())
        if done % 50 == 0 or done == total:
            print(f"  [{prefix}] {done}/{total}  (train={saved['train']} val={saved['val']} test={saved['test']})")

    final = sum(saved.values())
    print(f"  [{prefix}] Tamamlandi: {final}/{total}")
    return saved


# ── 1. RealVisXL (fotorealistik SDXL) ─────────────────────────────────────
print("\n[1/5] RealVisXL indiriliyor (300 gorsel)...")
save_images(
    load_dataset("bitmind/bm-realvisxl", split="train", streaming=True),
    prefix="realvisxl", train_n=200, val_n=50, test_n=50,
)

# ── 2. Mobius (fotorealistik diffusion) ───────────────────────────────────
print("\n[2/5] Mobius indiriliyor (230 gorsel)...")
save_images(
    load_dataset("bitmind/bm-mobius", split="train", streaming=True),
    prefix="mobius", train_n=150, val_n=40, test_n=40,
)

# ── 3. DiffFace-LDM (transformer tabanli LDM yuzler) ─────────────────────
print("\n[3/5] DiffFace-LDM indiriliyor (230 gorsel)...")
save_images(
    load_dataset("bitmind/DiffFace-LDM", split="train", streaming=True),
    prefix="ldm", train_n=150, val_n=40, test_n=40,
)

# ── 4. DALL-E 2 yuzler ────────────────────────────────────────────────────
print("\n[4/5] DALL-E 2 indiriliyor (230 gorsel)...")
save_images(
    load_dataset("SDbiaseval/dalle2-faces", split="train", streaming=True),
    prefix="dalle2", train_n=150, val_n=40, test_n=40,
)

# ── 5. Ek DALL-E 3 (daha fazla) ──────────────────────────────────────────
print("\n[5/5] Ek DALL-E 3 indiriliyor (300 gorsel)...")
# Mevcut dosyalarin ustune yazmamak icin bitis indeksinden basla
existing = len(list(TRAIN_DIR.glob("dalle3_*.jpg")))
print(f"  Mevcut DALL-E 3 train dosyasi: {existing}, devam ediliyor...")
saved_d3  = {"train": existing, "val": len(list(VAL_DIR.glob("dalle3_*.jpg"))),
             "test":  len(list((Path("data/processed/test/ai")).glob("dalle3_*.jpg")))}
targets_d3 = {"train": existing + 200, "val": saved_d3["val"] + 50, "test": saved_d3["test"] + 50}
total_d3   = 300
scanned_d3 = 0
skipped_d3 = 0

ds_d3 = load_dataset("ehristoforu/dalle-3-images", split="train", streaming=True)
for sample in ds_d3:
    if all(saved_d3[k] >= targets_d3[k] for k in saved_d3):
        break
    if scanned_d3 >= 20000:
        break
    scanned_d3 += 1

    img = sample.get("image")
    if not isinstance(img, Image.Image):
        continue
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.width < 128 or img.height < 128:
        continue

    if saved_d3["train"] < targets_d3["train"]:
        split, out_dir = "train", TRAIN_DIR
    elif saved_d3["val"] < targets_d3["val"]:
        split, out_dir = "val", VAL_DIR
    elif saved_d3["test"] < targets_d3["test"]:
        split, out_dir = "test", Path("data/processed/test/ai")
    else:
        break

    fname = out_dir / f"dalle3_{saved_d3[split]:05d}.jpg"
    if fname.exists():
        saved_d3[split] += 1
        skipped_d3 += 1
        continue

    img.save(fname, "JPEG", quality=92)
    saved_d3[split] += 1

    done = saved_d3["train"] - existing + saved_d3["val"] - (targets_d3["val"] - 50) + saved_d3["test"] - (targets_d3["test"] - 50)
    if done > 0 and (done % 50 == 0 or done == total_d3):
        print(f"  [dalle3+] +{done}/{total_d3} yeni gorsel")

print(f"  [dalle3+] Tamamlandi (skip={skipped_d3})")

# ── Ozet ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("Indirme tamamlandi! Guncel veri seti:")
for split in ["train", "val", "test"]:
    for cls in ["ai", "real"]:
        d = Path(f"data/processed/{split}/{cls}")
        n = sum(1 for _ in d.glob("*.*"))
        print(f"  {split}/{cls}: {n}")

print("\nAI gorsel turu dagilimi (train):")
from collections import Counter
prefixes = Counter()
for f in TRAIN_DIR.glob("*.jpg"):
    prefix = f.stem.rsplit("_", 1)[0]
    prefixes[prefix] += 1
for p, c in sorted(prefixes.items(), key=lambda x: -x[1]):
    print(f"  {p:20s}: {c}")
print("=" * 55)
