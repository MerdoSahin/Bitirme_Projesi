"""
Ek veri ekleme: 3-sinif model icin cesitlilik artirma.

  AI   : ideogram2 (+500), pixart2 (+500), wuerstchen (+300), kandinsky (+300)
  Deepfake: haywoodsloan/deepfakes (+300) veya alternatifler
  Real : Denge icin coco3 (+400), openimg (+300)

Kullanim: python add_more_diverse.py
"""
import os, sys, io
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path
from PIL import Image

BASE   = Path("data/processed")
SPLITS = ["train", "val", "test"]


def save_images(ds_iter, prefix, split_targets, dirs,
                img_key="image", max_scan=300000):
    saved   = {s: 0 for s in split_targets}
    scanned = 0
    total   = sum(split_targets.values())

    for sample in ds_iter:
        if all(saved[s] >= split_targets[s] for s in saved):
            break
        if scanned >= max_scan:
            print(f"  [{prefix}] max_scan ({max_scan}) asildi")
            break
        scanned += 1

        raw = None
        for key in (img_key, "image", "jpg", "png"):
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
            img = img.convert("RGB")
        if img.width < 128 or img.height < 128:
            continue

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
        if done % 100 == 0 or done == total:
            print(f"  [{prefix}] {done}/{total} "
                  f"(train={saved['train']} val={saved['val']} test={saved['test']})",
                  flush=True)

    print(f"  [{prefix}] Tamamlandi: {sum(saved.values())}", flush=True)
    return saved


def try_load(dataset_name, split_name="train", trust=False, config=None):
    from datasets import load_dataset
    try:
        kwargs = dict(split=split_name, streaming=True, trust_remote_code=trust)
        if config:
            ds = load_dataset(dataset_name, config, **kwargs)
        else:
            ds = load_dataset(dataset_name, **kwargs)
        print(f"  [{dataset_name}] yuklendi.", flush=True)
        return ds
    except Exception as e:
        print(f"  [!] {dataset_name} ({split_name}): {e}", flush=True)
        return None


def need(dirs, prefix, targets_map):
    existing = {s: len(list(dirs[s].glob(f"{prefix}_*.jpg"))) for s in SPLITS}
    return {s: max(0, targets_map[s] - existing[s]) for s in SPLITS}


ai_dirs   = {s: BASE / s / "ai"       for s in SPLITS}
real_dirs = {s: BASE / s / "real"     for s in SPLITS}
df_dirs   = {s: BASE / s / "deepfake" for s in SPLITS}

# ===========================================================================
# 1. AI: Daha fazla Ideogram (cesitli icerik)
# ===========================================================================
print("[1/7] Ideogram2 (500+120+120)...", flush=True)
t = need(ai_dirs, "ideogram2", {"train":500,"val":120,"test":120})
print(f"  Indirilecek: {t}", flush=True)
if sum(t.values()) > 0:
    ds = try_load("bitmind/ideogram-27k", "train")
    if ds:
        # Yeni prefix kullandigimiz icin atlamaya gerek yok, basindan baslayabiliriz
        save_images(ds, "ideogram2", t, ai_dirs, img_key="image",
                    max_scan=sum(t.values()) * 4)


# ===========================================================================
# 2. AI: Daha fazla PixArt-Alpha
# ===========================================================================
print("\n[2/7] PixArt2 (500+120+120)...", flush=True)
t = need(ai_dirs, "pixart2", {"train":500,"val":120,"test":120})
print(f"  Indirilecek: {t}", flush=True)
if sum(t.values()) > 0:
    ds = try_load("PixArt-alpha/PixArt-Eval-30K", "train")
    if ds:
        save_images(ds, "pixart2", t, ai_dirs, img_key="png",
                    max_scan=sum(t.values()) * 4)


# ===========================================================================
# 3. AI: Wuerstchen (farkli VAE)
# ===========================================================================
print("\n[3/7] Wuerstchen (300+80+80)...", flush=True)
t = need(ai_dirs, "wuerstchen", {"train":300,"val":80,"test":80})
print(f"  Indirilecek: {t}", flush=True)
if sum(t.values()) > 0:
    for name in ["bitmind/bm-wuerstchen-v2", "bitmind/bm-wuerstchen"]:
        ds = try_load(name, "train")
        if ds:
            save_images(ds, "wuerstchen", t, ai_dirs, img_key="image",
                        max_scan=sum(t.values()) * 4)
            break


# ===========================================================================
# 4. AI: Kandinsky
# ===========================================================================
print("\n[4/7] Kandinsky (300+80+80)...", flush=True)
t = need(ai_dirs, "kandinsky", {"train":300,"val":80,"test":80})
print(f"  Indirilecek: {t}", flush=True)
if sum(t.values()) > 0:
    for name in ["bitmind/bm-kandinsky-2-2", "bitmind/bm-kandinsky"]:
        ds = try_load(name, "train")
        if ds:
            save_images(ds, "kandinsky", t, ai_dirs, img_key="image",
                        max_scan=sum(t.values()) * 4)
            break


# ===========================================================================
# 5. Deepfake: Ek kaynaklar
# ===========================================================================
print("\n[5/7] Deepfake ek (300+80+80)...", flush=True)
t = need(df_dirs, "dfmore", {"train":300,"val":80,"test":80})
print(f"  Indirilecek: {t}", flush=True)
if sum(t.values()) > 0:
    found = False
    for name, split, key in [
        ("haywoodsloan/deepfakes",  "train",      "image"),
        ("haywoodsloan/deepfakes",  "validation", "image"),
        ("Wvolf/deepfake-dataset",  "train",      "image"),
        ("MesutBulent/deepfakes",   "train",      "image"),
    ]:
        ds = try_load(name, split)
        if ds:
            save_images(ds, "dfmore", t, df_dirs, img_key=key,
                        max_scan=sum(t.values()) * 8)
            found = True
            break
    if not found:
        print("  Ek deepfake kaynagi bulunamadi.", flush=True)


# ===========================================================================
# 6. Real: COCO ek (AI artisini dengele)
# ===========================================================================
print("\n[6/7] COCO3 gercek gorsel (400+100+100)...", flush=True)
t = need(real_dirs, "coco3", {"train":400,"val":100,"test":100})
print(f"  Indirilecek: {t}", flush=True)
if sum(t.values()) > 0:
    for name, split in [("detection-datasets/coco","val"),
                        ("detection-datasets/coco","train")]:
        ds = try_load(name, split)
        if ds:
            save_images(ds, "coco3", t, real_dirs, img_key="image",
                        max_scan=sum(t.values()) * 4)
            break


# ===========================================================================
# 7. Real: Flickr / imagenet cesitli
# ===========================================================================
print("\n[7/7] Ek real gorsel (300+80+80)...", flush=True)
t = need(real_dirs, "openimg", {"train":300,"val":80,"test":80})
print(f"  Indirilecek: {t}", flush=True)
if sum(t.values()) > 0:
    found = False
    for name, split, key in [
        ("jxie/flickr8k",          "test",       "image"),
        ("jxie/flickr8k",          "train",      "image"),
        ("zh-plus/tiny-imagenet",  "train",      "image"),
    ]:
        ds = try_load(name, split)
        if ds:
            save_images(ds, "openimg", t, real_dirs, img_key=key,
                        max_scan=sum(t.values()) * 6)
            found = True
            break
    if not found:
        print("  Ek real kaynak bulunamadi.", flush=True)


# ===========================================================================
# Ozet
# ===========================================================================
print("\n" + "=" * 65, flush=True)
print("Tamamlandi! Guncel dagilim:", flush=True)
for split in SPLITS:
    for cls in ["ai", "real", "deepfake"]:
        d = BASE / split / cls
        n = len(list(d.glob("*.jpg"))) if d.exists() else 0
        print(f"  {split}/{cls}: {n}", flush=True)

from collections import Counter
for cls in ["ai", "deepfake"]:
    prefixes = Counter()
    d = BASE / "train" / cls
    if d.exists():
        for f in d.glob("*.jpg"):
            prefix = f.stem.rsplit("_", 1)[0]
            prefixes[prefix] += 1
    print(f"\n  [{cls} train prefixleri]")
    for p, c in sorted(prefixes.items(), key=lambda x: -x[1]):
        print(f"    {p:25s}: {c}")
print("=" * 65, flush=True)
