"""
3-sinif icin veri hazirlik scripti.

Yapilan islemler:
  1. Mevcut deepfake/deepfake2 prefixli gorselleri ai/ -> deepfake/ klasorune tasir
  2. kenjon/deep-fake-face-swap'dan deepfake gorselleri indirir (700+150+150)
  3. poloclub/diffusiondb'den cesitli AI gorselleri indirir (500+120+120)
  4. nlphuji/flickr30k'dan cesitli gercek fotograflar indirir (500+120+120)

Kullanim: python add_3class_data.py
"""
import os, sys, io, shutil
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path
from PIL import Image

BASE  = Path("data/processed")
SPLITS = ["train", "val", "test"]


# ---------------------------------------------------------------------------
# Dizin kurulumu
# ---------------------------------------------------------------------------

for split in SPLITS:
    (BASE / split / "deepfake").mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Adim 1: Mevcut deepfake-labeled gorselleri ai/ -> deepfake/ tasima
# ---------------------------------------------------------------------------

def move_deepfake_images():
    print("[1/4] Mevcut deepfake/deepfake2 gorselleri tasiniyor...")
    moved = 0
    for split in SPLITS:
        src_dir = BASE / split / "ai"
        dst_dir = BASE / split / "deepfake"
        if not src_dir.exists():
            continue
        for f in list(src_dir.glob("*.jpg")):
            prefix = f.stem.rsplit("_", 1)[0]
            if prefix in ("deepfake", "deepfake2"):
                dst = dst_dir / f.name
                shutil.move(str(f), str(dst))
                moved += 1
    print(f"  {moved} gorsel tasindi.")


move_deepfake_images()


# ---------------------------------------------------------------------------
# Yardimci fonksiyon: gorsel kayit
# ---------------------------------------------------------------------------

def save_images(ds_iter, prefix, split_targets, dirs,
                img_key="image", max_scan=200000):
    """
    ds_iter: streaming dataset iteratoru
    split_targets: {"train": N, "val": N, "test": N}
    dirs: {"train": Path, "val": Path, "test": Path}
    """
    saved   = {s: 0 for s in split_targets}
    scanned = 0

    for sample in ds_iter:
        if all(saved[s] >= split_targets[s] for s in saved):
            break
        if scanned >= max_scan:
            print(f"  [{prefix}] max_scan asildi ({scanned})")
            break
        scanned += 1

        raw = sample.get(img_key) or sample.get("image") or sample.get("jpg")
        if raw is None:
            continue
        try:
            if isinstance(raw, (bytes, bytearray)):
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

        # Hangi split'e yazilacak
        split = None
        for s in ("train", "val", "test"):
            if saved[s] < split_targets[s]:
                split = s
                break
        if split is None:
            break

        out_path = dirs[split] / f"{prefix}_{saved[split]:05d}.jpg"
        img.save(out_path, "JPEG", quality=92)
        saved[split] += 1

        done = sum(saved.values())
        total = sum(split_targets.values())
        if done % 100 == 0 or done == total:
            print(f"  [{prefix}] {done}/{total} "
                  f"(train={saved['train']} val={saved['val']} test={saved['test']})")

    print(f"  [{prefix}] Tamamlandi: {sum(saved.values())}")
    return saved


# ---------------------------------------------------------------------------
# Adim 2: Deepfake gorselleri - kenjon/deep-fake-face-swap
# ---------------------------------------------------------------------------

print("\n[2/4] kenjon/deep-fake-face-swap indiriliyor (700+150+150)...")

df_dirs = {s: BASE / s / "deepfake" for s in SPLITS}

# Mevcut deepfake sayisini kontrol et
existing_df = {s: len(list(df_dirs[s].glob("*.jpg"))) for s in SPLITS}
print(f"  Mevcut deepfake: train={existing_df['train']} val={existing_df['val']} test={existing_df['test']}")

targets_df = {
    "train": max(0, 700 - existing_df["train"]),
    "val":   max(0, 150 - existing_df["val"]),
    "test":  max(0, 150 - existing_df["test"]),
}
print(f"  Indirilecek: {targets_df}")

if sum(targets_df.values()) > 0:
    try:
        from datasets import load_dataset

        # Once train split dene
        loaded = False
        for split_name in ["train", "validation", "test"]:
            try:
                ds = load_dataset(
                    "kenjon/deep-fake-face-swap",
                    split=split_name, streaming=True
                )
                # Kacini indirdigimizi takip et - train split yeterliyse buradan al
                need = sum(targets_df.values())
                if need > 0:
                    save_images(ds, "dfswap", targets_df, df_dirs,
                                img_key="image", max_scan=need * 8)
                    loaded = True
                    remaining = sum(max(0, targets_df[s] - len(list(df_dirs[s].glob("dfswap_*.jpg"))))
                                    for s in SPLITS)
                    if remaining == 0:
                        break
            except Exception as e:
                print(f"  [{split_name}] denendi, hata: {e}")

        if not loaded:
            print("  kenjon dataset yuklenemedi, atlaniyor.")

    except Exception as e:
        print(f"  [HATA] kenjon indirme: {e}")
else:
    print("  Hedef zaten karsilandi, atlaniyor.")


# ---------------------------------------------------------------------------
# Adim 3: Cesitli AI gorselleri - poloclub/diffusiondb
# (yuz-disi: genel sceneler, nesneler, manzaralar)
# ---------------------------------------------------------------------------

print("\n[3/4] poloclub/diffusiondb cesitli AI gorselleri indiriliyor (500+120+120)...")

ai_dirs = {s: BASE / s / "ai" for s in SPLITS}

# diffusiondb mevcut gorsel sayisi
existing_diff = {s: len(list(ai_dirs[s].glob("diffdb_*.jpg"))) for s in SPLITS}
targets_diff = {
    "train": max(0, 500 - existing_diff["train"]),
    "val":   max(0, 120 - existing_diff["val"]),
    "test":  max(0, 120 - existing_diff["test"]),
}
print(f"  Indirilecek: {targets_diff}")

if sum(targets_diff.values()) > 0:
    try:
        from datasets import load_dataset

        # 2m_first_5k veya large_random_1k dene
        for subset in ["2m_first_5k", "large_random_1k", "2m_first_1k"]:
            try:
                ds = load_dataset("poloclub/diffusiondb",
                                  subset, split="train", streaming=True)
                save_images(ds, "diffdb", targets_diff, ai_dirs,
                            img_key="image", max_scan=sum(targets_diff.values()) * 5)
                break
            except Exception as e:
                print(f"  [{subset}] denendi, hata: {e}")
    except Exception as e:
        print(f"  [HATA] diffusiondb: {e}")
else:
    print("  Hedef zaten karsilandi, atlaniyor.")


# ---------------------------------------------------------------------------
# Adim 4: Cesitli gercek fotograflar - nlphuji/flickr30k
# (yuz-disi: sehir, hayvan, spor, ic mekan vs.)
# ---------------------------------------------------------------------------

print("\n[4/4] nlphuji/flickr30k gercek fotograflar indiriliyor (500+120+120)...")

real_dirs = {s: BASE / s / "real" for s in SPLITS}

existing_flk = {s: len(list(real_dirs[s].glob("flickr30k_*.jpg"))) for s in SPLITS}
targets_flk = {
    "train": max(0, 500 - existing_flk["train"]),
    "val":   max(0, 120 - existing_flk["val"]),
    "test":  max(0, 120 - existing_flk["test"]),
}
print(f"  Indirilecek: {targets_flk}")

if sum(targets_flk.values()) > 0:
    try:
        from datasets import load_dataset

        loaded_flickr = False
        for ds_name, key in [
            ("nlphuji/flickr30k", "image"),
            ("jxie/flickr8k",     "image"),
            ("reach-vb/random-images", "image"),
        ]:
            try:
                ds = load_dataset(ds_name, split="test", streaming=True)
                save_images(ds, "flickr30k", targets_flk, real_dirs,
                            img_key=key, max_scan=sum(targets_flk.values()) * 5)
                loaded_flickr = True
                break
            except Exception as e:
                print(f"  [{ds_name}] denendi, hata: {e}")

        if not loaded_flickr:
            print("  Hicbir flickr kaynagi yuklenemedi, atlaniyor.")

    except Exception as e:
        print(f"  [HATA] flickr30k: {e}")
else:
    print("  Hedef zaten karsilandi, atlaniyor.")


# ---------------------------------------------------------------------------
# Ozet
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("Veri hazirligi tamamlandi! Guncel dagilim:")
for split in SPLITS:
    for cls in ["ai", "real", "deepfake"]:
        d = BASE / split / cls
        n = len(list(d.glob("*.jpg"))) if d.exists() else 0
        print(f"  {split}/{cls}: {n}")

print("\nDeepfake prefix dagilimi (train):")
from collections import Counter
prefixes = Counter()
for f in (BASE / "train" / "deepfake").glob("*.jpg"):
    prefix = f.stem.rsplit("_", 1)[0]
    prefixes[prefix] += 1
for p, c in sorted(prefixes.items(), key=lambda x: -x[1]):
    print(f"  {p:25s}: {c}")
print("=" * 60)
