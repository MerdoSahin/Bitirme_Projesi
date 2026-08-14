"""
Dataset Download Script — AI Image Detection
=============================================
Hedef: 500 AI + 500 Gerçek = 1000 görsel

AI kaynakları (DOĞRULANMIŞ çalışıyor):
  • fcsn37/AI-image-detection-this-person-does-not-exist  → GAN yüzleri (200)
  • fcsn37/AI-image-detection-AI-generated                → Diffusion görselleri (300)

Gerçek kaynaklar (önceki çalışmadan):
  • lansinuote/gen.1.celeba  → CelebA yüzleri       (250) — zaten indirildi
  • COCO val2017 CDN         → Genel sahneler       (250) — zaten indirildi

Kullanım:
    python download_data.py
    python download_data.py --ai_gan 200 --ai_sd 300 --real_face 250 --real_scene 250
"""

import os
import io
import json
import shutil
import random
import zipfile
import argparse
import urllib.request
from pathlib import Path
from typing import Optional

from PIL import Image
from tqdm import tqdm

# ──────────────────────────────────────────────
RAW_AI_DIR   = Path("data/raw/ai")
RAW_REAL_DIR = Path("data/raw/real")
MIN_DIM      = 128
COCO_ANN_URL  = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG_BASE = "http://images.cocodataset.org/val2017/"
# ──────────────────────────────────────────────


def ensure(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def count_images(directory: Path) -> int:
    if not directory.exists():
        return 0
    return len([f for f in directory.rglob("*")
                if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])


def save_img(pil_img: Image.Image, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    pil_img.convert("RGB").save(str(dest), "JPEG", quality=92)


def hf_img_from_item(item: dict) -> Optional[Image.Image]:
    """Extract a PIL Image from a HuggingFace dataset item."""
    for key in ["image", "img", "photo", "face"]:
        val = item.get(key)
        if val is None:
            continue
        try:
            if isinstance(val, Image.Image):
                return val
            if isinstance(val, dict) and "bytes" in val:
                return Image.open(io.BytesIO(val["bytes"]))
            if isinstance(val, (bytes, bytearray)):
                return Image.open(io.BytesIO(val))
        except Exception:
            continue
    return None


def fetch_url(url: str, timeout: int = 30) -> Optional[bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read()
    except Exception:
        return None


# ══════════════════════════════════════════════
# HuggingFace generic downloader
# ══════════════════════════════════════════════

def download_hf_dataset(
    dataset_id: str,
    split: str,
    n: int,
    out_dir: Path,
    prefix: str,
    label_filter: Optional[int] = None,   # label kolonunu filtrele
    config: Optional[str] = None,
) -> int:
    """Herhangi bir HF görsel datasetinden n tane indir."""
    ensure(out_dir)
    existing = count_images(out_dir)
    need = n - existing
    if need <= 0:
        return existing

    from datasets import load_dataset

    kwargs = dict(split=split, streaming=True)
    if config:
        kwargs["name"] = config

    ds = load_dataset(dataset_id, **kwargs)

    saved = existing
    pbar = tqdm(total=need, desc=f"  {dataset_id.split('/')[-1][:30]}")

    for item in ds:
        if saved >= n:
            break

        # Label filtresi
        if label_filter is not None:
            lbl = item.get("label", item.get("class_", None))
            if lbl != label_filter:
                continue

        img = hf_img_from_item(item)
        if img is None:
            continue

        try:
            w, h = img.size
            if w < MIN_DIM or h < MIN_DIM:
                continue
            dest = out_dir / f"{prefix}_{saved:05d}.jpg"
            save_img(img, dest)
            saved += 1
            pbar.update(1)
        except Exception:
            continue

    pbar.close()
    return saved


# ══════════════════════════════════════════════
# AI görseller — GAN yüzleri
# ══════════════════════════════════════════════

def download_gan_faces(n: int, out_dir: Path) -> int:
    ensure(out_dir)
    existing = count_images(out_dir)
    if existing >= n:
        print(f"  Zaten {existing} GAN görseli var — atlanıyor.")
        return existing

    print(f"\n[AI/GAN] {n} GAN yüzü indiriliyor ...")
    print("  Kaynak: fcsn37/AI-image-detection-this-person-does-not-exist")

    try:
        saved = download_hf_dataset(
            "fcsn37/AI-image-detection-this-person-does-not-exist",
            split="train",
            n=n,
            out_dir=out_dir,
            prefix="gan",
        )
        print(f"  GAN: {saved}/{n} görsel kaydedildi.")

        # Eksik varsa yedek kaynak dene
        if saved < n:
            print(f"  Eksik {n-saved} görsel için 34data/140k-real-fake-faces-fake deneniyor ...")
            saved += download_hf_dataset(
                "34data/140k-real-fake-faces-fake",
                split="train",
                n=n - saved,
                out_dir=out_dir,
                prefix="gan2",
            )

        return saved
    except Exception as e:
        print(f"  GAN indirme hatası: {e}")
        return count_images(out_dir)


# ══════════════════════════════════════════════
# AI görseller — Diffusion / MidJourney
# ══════════════════════════════════════════════

def download_diffusion_images(n: int, out_dir: Path) -> int:
    ensure(out_dir)
    existing = count_images(out_dir)
    if existing >= n:
        print(f"  Zaten {existing} diffusion görseli var — atlanıyor.")
        return existing

    print(f"\n[AI/Diffusion] {n} AI-üretilmiş görsel indiriliyor ...")

    sources = [
        ("fcsn37/AI-image-detection-AI-generated",            "train", "diff", None),
        ("ideepankarsharma2003/MidJourney-generated-images",   "train", "mj",   None),
        ("Phuong2611/fake-face-5000",                          "train", "fake5", None),
        ("Hemg/ai-vs-real-image-detection",                    "train", "hemg",  1),  # label=1 → AI
    ]

    saved = existing
    for ds_id, split, prefix, lf in sources:
        if saved >= n:
            break
        print(f"  Kaynak: {ds_id}")
        try:
            got = download_hf_dataset(
                ds_id, split=split, n=n - saved,
                out_dir=out_dir, prefix=prefix, label_filter=lf,
            )
            saved += got
            print(f"  {ds_id.split('/')[-1]}: {got} görsel  (toplam: {saved}/{n})")
        except Exception as e:
            print(f"  {ds_id}: HATA — {str(e)[:70]}")

    return saved


# ══════════════════════════════════════════════
# Gerçek görseller — yüzler
# ══════════════════════════════════════════════

def download_real_faces(n: int, out_dir: Path) -> int:
    ensure(out_dir)
    existing = count_images(out_dir)
    if existing >= n:
        print(f"  Zaten {existing} gerçek yüz var — atlanıyor.")
        return existing

    print(f"\n[Gerçek/Yüz] {n} gerçek yüz indiriliyor ...")

    sources = [
        ("lansinuote/gen.1.celeba",  "train", "celeba", None),
        ("Hemg/ai-vs-real-image-detection", "train", "real_hemg", 0),  # label=0 → gerçek
        ("34data/140k-real-fake-faces-real", "train", "real140k", None),
    ]

    saved = existing
    for ds_id, split, prefix, lf in sources:
        if saved >= n:
            break
        print(f"  Kaynak: {ds_id}")
        try:
            got = download_hf_dataset(
                ds_id, split=split, n=n - saved,
                out_dir=out_dir, prefix=prefix, label_filter=lf,
            )
            saved += got
            print(f"  {ds_id.split('/')[-1]}: {got} görsel  (toplam: {saved}/{n})")
        except Exception as e:
            print(f"  {ds_id}: HATA — {str(e)[:70]}")

    return saved


# ══════════════════════════════════════════════
# Gerçek görseller — genel sahneler (COCO)
# ══════════════════════════════════════════════

def download_coco_scenes(n: int, out_dir: Path) -> int:
    ensure(out_dir)
    existing = count_images(out_dir)
    if existing >= n:
        print(f"  Zaten {existing} COCO görseli var — atlanıyor.")
        return existing

    print(f"\n[COCO] {n} gerçek sahne görseli indiriliyor ...")

    ann_zip = Path("data/raw/coco_annotations.zip")
    # Bozuk/eksik dosyayı temizle
    if ann_zip.exists() and ann_zip.stat().st_size < 100_000:
        ann_zip.unlink()

    if not ann_zip.exists():
        print("  COCO annotation index indiriliyor (≈241 MB) ...")
        raw = fetch_url(COCO_ANN_URL, timeout=180)
        if raw:
            ann_zip.write_bytes(raw)
            print(f"  İndirildi: {len(raw)//1024//1024} MB")
        else:
            print("  COCO erişilemedi — Picsum fallback.")
            return download_picsum(n - existing, out_dir, existing)

    try:
        with zipfile.ZipFile(ann_zip) as zf:
            with zf.open("annotations/instances_val2017.json") as f:
                filenames = [img["file_name"] for img in json.load(f)["images"]]
    except Exception as e:
        print(f"  Annotation hatası: {e} → Picsum fallback")
        return download_picsum(n - existing, out_dir, existing)

    random.shuffle(filenames)
    saved = existing
    pbar = tqdm(total=n - existing, desc="  COCO sahneler")

    for fname in filenames:
        if saved >= n:
            break
        raw = fetch_url(COCO_IMG_BASE + fname, timeout=20)
        if not raw:
            continue
        try:
            img = Image.open(io.BytesIO(raw))
            if img.size[0] < MIN_DIM or img.size[1] < MIN_DIM:
                continue
            save_img(img, out_dir / f"coco_{saved:05d}.jpg")
            saved += 1
            pbar.update(1)
        except Exception:
            continue

    pbar.close()
    return saved


def download_picsum(n: int, out_dir: Path, offset: int = 0) -> int:
    ensure(out_dir)
    print(f"  [Picsum] {n} gerçek fotoğraf (fallback) ...")
    saved = 0
    pbar = tqdm(total=n, desc="  Picsum")
    for i in range(n * 3):
        if saved >= n:
            break
        raw = fetch_url(f"https://picsum.photos/seed/{offset+i*7}/512/512", timeout=20)
        if not raw:
            continue
        try:
            img = Image.open(io.BytesIO(raw))
            if img.size[0] < MIN_DIM or img.size[1] < MIN_DIM:
                continue
            save_img(img, out_dir / f"picsum_{offset+saved:05d}.jpg")
            saved += 1
            pbar.update(1)
        except Exception:
            continue
    pbar.close()
    return saved


# ══════════════════════════════════════════════
# SPLIT — train / val / test
# ══════════════════════════════════════════════

def split_dataset(
    raw_ai   : Path = RAW_AI_DIR,
    raw_real : Path = RAW_REAL_DIR,
    out      : Path = Path("data/processed"),
    train_r  : float = 0.70,
    val_r    : float = 0.15,
    seed     : int   = 42,
):
    random.seed(seed)
    print("\n[Split] train/val/test ayrıştırılıyor ...")
    exts = {".jpg", ".jpeg", ".png", ".webp"}

    for label, raw_dir in [("ai", raw_ai), ("real", raw_real)]:
        imgs = [p for p in raw_dir.rglob("*") if p.suffix.lower() in exts]
        random.shuffle(imgs)
        n = len(imgs)
        if n == 0:
            print(f"  {label}: görsel yok, atlanıyor.")
            continue
        n_tr = int(n * train_r)
        n_va = int(n * val_r)

        splits = {
            "train": imgs[:n_tr],
            "val":   imgs[n_tr : n_tr + n_va],
            "test":  imgs[n_tr + n_va :],
        }
        for split_name, files in splits.items():
            dst = out / split_name / label
            dst.mkdir(parents=True, exist_ok=True)
            for i, src in enumerate(files):
                dest = dst / f"{label}_{i:05d}{src.suffix}"
                if not dest.exists():
                    shutil.copy2(src, dest)
        print(f"  {label:4s}: {len(splits['train'])} train | {len(splits['val'])} val | {len(splits['test'])} test")


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ai_gan",     type=int, default=200)
    p.add_argument("--ai_sd",      type=int, default=300)
    p.add_argument("--real_face",  type=int, default=250)
    p.add_argument("--real_scene", type=int, default=250)
    p.add_argument("--skip_split", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    print("=" * 62)
    print("  AI Görsel Tespiti — Veri Seti İndirme")
    total_target = args.ai_gan + args.ai_sd + args.real_face + args.real_scene
    print(f"  Hedef: {args.ai_gan+args.ai_sd} AI + {args.real_face+args.real_scene} Gerçek = {total_target} toplam")
    print("=" * 62)

    n_gan   = download_gan_faces       (args.ai_gan,      RAW_AI_DIR   / "gan")
    n_diff  = download_diffusion_images(args.ai_sd,       RAW_AI_DIR   / "diffusion")
    n_face  = download_real_faces      (args.real_face,   RAW_REAL_DIR / "faces")
    n_coco  = download_coco_scenes     (args.real_scene,  RAW_REAL_DIR / "scenes")

    total_ai   = n_gan + n_diff
    total_real = n_face + n_coco

    print("\n" + "=" * 62)
    print("  İndirme Özeti")
    print("=" * 62)
    print(f"  AI görseller : {n_diff} diffusion  +  {n_gan} GAN  =  {total_ai}")
    print(f"  Gerçek görs. : {n_face} yüz  +  {n_coco} sahne  =  {total_real}")
    print(f"  TOPLAM       : {total_ai + total_real}")

    if not args.skip_split:
        split_dataset()

    print("\n  Veri seti hazır. Şimdi: python main.py --mode train")


if __name__ == "__main__":
    main()
