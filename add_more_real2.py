"""
Yeni gercek fotograf ekle - AI artisiyla denge korumak icin:
  - Flickr 8K        (jxie/flickr8k)                      - cesitli gercek dunya sahneleri
  - COCO Detection   (detection-datasets/coco)             - gunluk hayat, insanlar, ortamlar
  - Human Parsing +  (mattmdjaga/human_parsing_dataset)    - insan fotograflari, ek porsiyon

Kullanim: python add_more_real2.py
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


def save_real(ds_iter, prefix, train_n, val_n, test_n,
              img_key="image", min_size=80, max_scan=120000, skip_first=0):
    """skip_first: streaming datasette ilk N ornegi atla (zaten kayitli olanlari pas gec)."""
    saved   = {"train": 0, "val": 0, "test": 0}
    targets = {"train": train_n, "val": val_n, "test": test_n}
    total   = train_n + val_n + test_n
    scanned = 0
    skipped = 0

    dirs = {"train": TRAIN_DIR, "val": VAL_DIR, "test": TEST_DIR}

    for sample in ds_iter:
        if all(saved[k] >= targets[k] for k in saved):
            break
        if scanned >= max_scan:
            print(f"  [{prefix}] max_scan asildi: {sum(saved.values())}/{total}")
            break

        # skip_first kadar ornegi atla
        if skipped < skip_first:
            skipped += 1
            continue

        scanned += 1

        img = sample.get(img_key)
        if img is None:
            continue
        if not isinstance(img, Image.Image):
            continue
        if img.mode != "RGB":
            img = img.convert("RGB")
        if img.width < min_size or img.height < min_size:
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
        if done % 100 == 0 or done == total:
            print(f"  [{prefix}] {done}/{total}  "
                  f"(train={saved['train']} val={saved['val']} test={saved['test']})")

    print(f"  [{prefix}] Tamamlandi: {sum(saved.values())}/{total}")
    return saved


# ── 1. Flickr 8K (cesitli gercek fotograf — insanlar, dogal ortamlar) ─────────
print("[1/3] Flickr 8K indiriliyor (250+70+70=390 gorsel)...")
try:
    ds = load_dataset("jxie/flickr8k", split="train", streaming=True)
    save_real(ds, "flickr_real", train_n=250, val_n=70, test_n=70)
except Exception as e:
    print(f"  [HATA] flickr8k: {e}")

# ── 2. COCO Detection (gunluk hayat sahneleri — sokak, spor, ev ici) ──────────
print("\n[2/3] COCO Detection indiriliyor (250+70+70=390 gorsel)...")
try:
    ds = load_dataset("detection-datasets/coco", split="train", streaming=True)
    save_real(ds, "coco2_real", train_n=250, val_n=70, test_n=70)
except Exception as e:
    print(f"  [HATA] coco detection: {e}")

# ── 3. Human Parsing ek porsiyon (ilk 300 zaten kayitli, 300'den devam et) ────
print("\n[3/3] Human Parsing ek insan fotograflari (200+60+60=320 gorsel)...")
try:
    ds = load_dataset("mattmdjaga/human_parsing_dataset", split="train", streaming=True)
    # human_real_XXXXX.jpg olarak kaydedilecek — mevcut 00000-00299 atlanacak
    # Yeni dosyalar: human2_real_XXXXX.jpg (farkli prefix, cakisma yok)
    save_real(ds, "human2_real", train_n=200, val_n=60, test_n=60,
              skip_first=375)  # 300 train+75 val zaten alindi, 375'ten devam
except Exception as e:
    print(f"  [HATA] human parsing ek: {e}")

# ── Ozet ───────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Gercek fotograf ekleme tamamlandi! Guncel veri seti:")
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

n_ai   = sum(1 for _ in Path("data/processed/train/ai").glob("*.*"))
n_real = sum(1 for _ in TRAIN_DIR.glob("*.*"))
ratio  = n_ai / n_real if n_real else 0
print(f"\nAI:Real = {n_ai}:{n_real}  Oran={ratio:.3f}:1")
print("=" * 60)
