"""
Cesitli deepfake kaynaklarından ek veri indirir.
Hedef: mevcut 700 deepfake'e +800-1000 ekleme (farkli yontemler).

Kaynaklar (sirasıyla denenir):
  1. OpenRL/FaceForensics++ gorsel parcalari
  2. NouRed/FaceForensics-dataset
  3. TrainingDataPro/deepfake-face
  4. bitmind/DeepFake-Detection-Challenge
  5. eliolio/dfdc-deepfake
  6. Daha fazla kenjon (validation kismindaki farkli bolum)
  7. haywoodsloan/deepfakes (trust_remote_code ile tekrar dene)

Kullanim: python add_deepfake_diverse.py
"""
import os, sys, io
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path
from PIL import Image

BASE   = Path("data/processed")
SPLITS = ["train", "val", "test"]
df_dirs = {s: BASE / s / "deepfake" for s in SPLITS}

print("Mevcut deepfake sayisi:")
for s in SPLITS:
    n = len(list(df_dirs[s].glob("*.jpg")))
    print(f"  {s}: {n}")


def save_images(ds_iter, prefix, split_targets, dirs,
                img_keys=("image","jpg","png","pixel_values"),
                min_size=128, max_scan=500000):
    saved   = {s: 0 for s in split_targets}
    scanned = 0
    total   = sum(split_targets.values())

    for sample in ds_iter:
        if all(saved[s] >= split_targets[s] for s in saved):
            break
        if scanned >= max_scan:
            print(f"  [{prefix}] max_scan asildi", flush=True)
            break
        scanned += 1

        raw = None
        for key in img_keys:
            raw = sample.get(key)
            if raw is not None:
                break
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
            try:
                img = img.convert("RGB")
            except Exception:
                continue
        if img.width < min_size or img.height < min_size:
            continue

        split = None
        for s in ("train", "val", "test"):
            if saved[s] < split_targets[s]:
                split = s
                break
        if split is None:
            break

        out = dirs[split] / f"{prefix}_{saved[split]:05d}.jpg"
        img.save(out, "JPEG", quality=92)
        saved[split] += 1

        done = sum(saved.values())
        if done % 100 == 0 or done == total:
            print(f"  [{prefix}] {done}/{total} "
                  f"(tr={saved['train']} v={saved['val']} te={saved['test']})", flush=True)

    print(f"  [{prefix}] Tamamlandi: {sum(saved.values())}", flush=True)
    return saved


def need(prefix, targets_map):
    existing = {s: len(list(df_dirs[s].glob(f"{prefix}_*.jpg"))) for s in SPLITS}
    return {s: max(0, targets_map[s] - existing[s]) for s in SPLITS}


def try_load(name, split="train", trust=False, config=None):
    from datasets import load_dataset
    try:
        kw = dict(split=split, streaming=True, trust_remote_code=trust)
        ds = load_dataset(name, config, **kw) if config else load_dataset(name, **kw)
        print(f"  [OK] {name} ({split})", flush=True)
        return ds
    except Exception as e:
        print(f"  [--] {name} ({split}): {e}", flush=True)
        return None


# ── Sahte/deepfake olarak isaretli ornekleri filtreleyen yardimci ──────────
def filter_fake(ds, label_key="label", fake_values=(1, "fake", "FAKE", "Fake")):
    """Sadece deepfake/fake olarak etiketli ornekleri dondurur."""
    for sample in ds:
        lbl = sample.get(label_key)
        if lbl in fake_values or str(lbl).lower() in ("1","fake","deepfake"):
            yield sample


# ===========================================================================
# 1. FaceForensics++ tabanlı kaynaklar
# ===========================================================================
print("\n[1] FaceForensics++ kaynaklar deneniyor...", flush=True)
t = need("ff_plus", {"train": 400, "val": 80, "test": 80})
print(f"  Hedef: {t}", flush=True)

if sum(t.values()) > 0:
    found = False
    for name, split, trust in [
        ("NouRed/FaceForensics-dataset",      "train",      False),
        ("NouRed/FaceForensics-dataset",      "test",       False),
        ("OpenRL/FaceForensics_compressed_videos", "train", False),
        ("FaceForensics/FaceForensics",       "train",      False),
    ]:
        ds = try_load(name, split, trust)
        if ds:
            save_images(ds, "ff_plus", t, df_dirs, max_scan=sum(t.values()) * 10)
            found = True
            break
    if not found:
        print("  FaceForensics++ kaynagi bulunamadi.", flush=True)


# ===========================================================================
# 2. DFDC (Deepfake Detection Challenge) kaynaklar
# ===========================================================================
print("\n[2] DFDC kaynaklar deneniyor...", flush=True)
t = need("dfdc", {"train": 300, "val": 60, "test": 60})
print(f"  Hedef: {t}", flush=True)

if sum(t.values()) > 0:
    found = False
    for name, split, trust in [
        ("bitmind/DeepFake-Detection-Challenge", "train", False),
        ("eliolio/dfdc-deepfake",                "train", False),
        ("TempoFunk/dfdc-deepfake-frames",       "train", False),
        ("deepfake-detection/dfdc",              "train", False),
    ]:
        ds = try_load(name, split, trust)
        if ds:
            save_images(ds, "dfdc", t, df_dirs, max_scan=sum(t.values()) * 10)
            found = True
            break
    if not found:
        print("  DFDC kaynagi bulunamadi.", flush=True)


# ===========================================================================
# 3. TrainingDataPro ve diger cesitli kaynaklar
# ===========================================================================
print("\n[3] Diger deepfake kaynaklar deneniyor...", flush=True)
t = need("dfmisc", {"train": 300, "val": 60, "test": 60})
print(f"  Hedef: {t}", flush=True)

if sum(t.values()) > 0:
    found = False
    for name, split, trust in [
        ("TrainingDataPro/deepfake-face",         "train",      False),
        ("haywoodsloan/deepfakes",                "train",      True),
        ("haywoodsloan/deepfakes",                "validation", True),
        ("Wvolf/deepfake-dataset",               "train",      True),
        ("MesutBulent/deepfakes",                "train",      False),
        ("AIML-TUDA/LSDF-Deepfake",             "train",      False),
        ("bitmind/CelebDF-v2-DeepFake",          "train",      False),
        ("bitmind/FaceForensics",                "train",      False),
    ]:
        ds = try_load(name, split, trust)
        if ds:
            save_images(ds, "dfmisc", t, df_dirs, max_scan=sum(t.values()) * 10)
            found = True
            break
    if not found:
        print("  Ek deepfake kaynagi bulunamadi.", flush=True)


# ===========================================================================
# 4. Label-filtered: fake olarak isaretli ornekleri cek
# ===========================================================================
print("\n[4] Label-filtered deepfake kaynaklar deneniyor...", flush=True)
t = need("dflbl", {"train": 200, "val": 50, "test": 50})
print(f"  Hedef: {t}", flush=True)

if sum(t.values()) > 0:
    found = False
    for name, split, trust, lkey in [
        ("Computational-Robot/deepfakes",  "train", False, "label"),
        ("prithivMLmods/Deepfake-vs-Real", "train", False, "label"),
        ("dima806/deepfake_vs_real_image_detection", "train", False, "label"),
        ("Hemg/deepfake-and-real-images",  "train", False, "label"),
        ("birdy11/deepfake-detection",     "train", False, "label"),
    ]:
        ds = try_load(name, split, trust)
        if ds:
            fake_stream = filter_fake(ds, label_key=lkey)
            save_images(fake_stream, "dflbl", t, df_dirs, max_scan=sum(t.values()) * 20)
            found = True
            break
    if not found:
        print("  Label-filtered kaynak bulunamadi.", flush=True)


# ===========================================================================
# Ozet
# ===========================================================================
print("\n" + "=" * 60, flush=True)
print("Tamamlandi! Deepfake dagilimi:", flush=True)
for s in SPLITS:
    n = len(list(df_dirs[s].glob("*.jpg")))
    print(f"  {s}/deepfake: {n}", flush=True)

from collections import Counter
prefixes = Counter()
for f in df_dirs["train"].glob("*.jpg"):
    prefix = f.stem.rsplit("_", 1)[0]
    prefixes[prefix] += 1
print("\nTrain prefix dagilimi:")
for p, c in sorted(prefixes.items(), key=lambda x: -x[1]):
    print(f"  {p:25s}: {c}")
print("=" * 60, flush=True)
