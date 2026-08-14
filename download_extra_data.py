"""
50,000 gorsel hedefi icin ek veri indirme.
Mevcut : AI=5670  Real=5850  Deepfake=2140  Toplam=13660
Hedef  : AI=16667 Real=16666 Deepfake=16667 Toplam=50000

Kaynaklar:
  Deepfake : kenjon/deep-fake-face-swap (train split)             prefix=dfswap2    (+14527)
  AI       : bitmind/ideogram-27k                                  prefix=ideogram3  (+10997)
  Real (1) : bitmind/bm-real                                       prefix=bmreal     (~7000)
  Real (2) : bitmind/ffhq-256_training_untransformed_faces         prefix=ffhq2_real (~3817)

Dagitim 70/15/15 (train/val/test) her kaynak icin.
"""
import os, sys, io
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['HF_DATASETS_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'

import time
from pathlib import Path
from PIL import Image, UnidentifiedImageError

BASE     = Path("data/processed")
MIN_SIZE = 64   # minimum gorsel boyutu (piksel)

# ---- Indirme plani ----------------------------------------------------------
#
# Her entry: (dataset_id, hf_split, prefix, quotas_dict, skip_n)
#   quotas_dict : kac gorsel istedigimiz {"train": N, "val": N, "test": N}
#   skip_n      : veri setinin basindaki bu kadar ornegi atla
#                 (zaten indirilmis olanlari tekrar almamak icin)
# ----------------------------------------------------------------------------
PLAN = {
    # Deepfake tamamlandi: train redistribution ile val/test dolduruldu
    "ai": [
        (
            "bitmind/ideogram-27k", "train", "ideogram3",
            {"train": 7698, "val": 1650, "test": 1649},
            1500,    # skip gorsel indirilmeden yapiliyor (duzeltildi)
        ),
    ],
    "real": [
        (
            "bitmind/bm-real", "train", "bmreal",
            {"train": 4900, "val": 1050, "test": 1050},
            0,
        ),
        (
            # Yedek: FFHQ-256 (70K gorsel, ~800 zaten ffhq_real olarak var)
            "bitmind/ffhq-256_training_untransformed_faces", "train", "ffhq2_real",
            {"train": 2671, "val": 573, "test": 572},
            1000,
        ),
    ],
}


def next_index(folder: Path, prefix: str) -> int:
    """Klasordeki prefix icin bir sonraki bos indeksi dondur."""
    existing = sorted(folder.glob(f"{prefix}_?????.jpg"))
    if not existing:
        return 0
    return int(existing[-1].stem.rsplit("_", 1)[-1]) + 1


def download_source(cls, ds_id, hf_split, prefix, quotas, skip_n):
    from datasets import load_dataset

    print(f"\n  [{cls.upper()}/{prefix}] {ds_id}  split={hf_split}  skip={skip_n}")

    # --- Her split icin hedef klasor + baslangic indeksi ---
    splits_order = []
    for sp in ("train", "val", "test"):
        n = quotas.get(sp, 0)
        if n <= 0:
            continue
        folder = BASE / sp / cls
        folder.mkdir(parents=True, exist_ok=True)
        existing = sorted(folder.glob(f"{prefix}_?????.jpg"))
        existing_count = len(existing)
        if existing_count >= n:
            print(f"    {sp}: hedef={n}  mevcut={existing_count}  TAMAM, atlanıyor.")
            continue
        remaining = n - existing_count
        idx = int(existing[-1].stem.rsplit("_", 1)[-1]) + 1 if existing else 0
        splits_order.append([sp, folder, remaining, idx, 0])
        print(f"    {sp}: hedef={n}  mevcut={existing_count}  kalan={remaining}  idx={idx}")

    if not splits_order:
        print("    Tum kotalar dolu, atlaniyor.")
        return 0

    # Zaten kaydedilmis gorsel sayisi kadar stream'i atla (duplicate onleme)
    total_existing = sum(
        len(list((BASE / sp / cls).glob(f"{prefix}_?????.jpg")))
        for sp in ("train", "val", "test")
    )
    effective_skip = skip_n + total_existing
    print(f"    Effective skip: {effective_skip} (original={skip_n} + existing={total_existing})")

    ds = load_dataset(ds_id, split=hf_split, streaming=True)

    skipped   = 0
    total_saved = 0
    si        = 0

    t0 = time.time()

    try:
      for sample in ds:
        if si >= len(splits_order):
            break

        if skipped < effective_skip:
            skipped += 1
            continue

        # --- Ham gorseli al (network/decode hatalari yakala) ---
        try:
            raw = sample.get("image") or sample.get("img") or sample.get("jpg")
        except Exception:
            continue
        if raw is None:
            continue

        # --- PIL'e donustur ---
        try:
            if isinstance(raw, bytes):
                img = Image.open(io.BytesIO(raw)).convert("RGB")
            elif isinstance(raw, Image.Image):
                img = raw.convert("RGB")
            else:
                continue
            if img.width < MIN_SIZE or img.height < MIN_SIZE:
                continue
        except (UnidentifiedImageError, Exception):
            continue

        # --- Label filtresi (saakshigupta ve benzeri multi-label setler icin) ---
        label = sample.get("label")
        if label is not None:
            # deepfake sinifi: label=1 veya "fake"/"deepfake" anlamina gelen deger
            if cls == "deepfake":
                if isinstance(label, str) and label.lower() not in ("fake", "deepfake", "1"):
                    continue
                if isinstance(label, int) and label == 0:
                    continue
            elif cls == "real":
                if isinstance(label, str) and label.lower() not in ("real", "0"):
                    continue
                if isinstance(label, int) and label == 1:
                    continue

        # --- Kaydet ---
        sp, folder, quota, next_idx, saved = splits_order[si]
        fname = folder / f"{prefix}_{next_idx:05d}.jpg"
        img.save(fname, "JPEG", quality=92)
        splits_order[si][3] += 1   # next_idx
        splits_order[si][4] += 1   # saved
        total_saved += 1

        # --- Ilerleme raporu ---
        if splits_order[si][4] % 500 == 0:
            elapsed = time.time() - t0
            print(f"    [{sp}] {splits_order[si][4]}/{quota}  ({elapsed:.0f}s)")

        # --- Bu split doldu mu? ---
        if splits_order[si][4] >= quota:
            print(f"    [{sp}] TAMAMLANDI: {quota} gorsel")
            si += 1

    except Exception as e:
        print(f"  [UYARI] Streaming kesintisi: {e} — {total_saved} gorsel kaydedildi, devam edilecek.")

    for sp, folder, quota, _, saved in splits_order:
        if saved < quota:
            print(f"    UYARI [{sp}]: hedef={quota}  indirilen={saved}  (kaynak yetersiz olabilir)")

    print(f"  [{cls.upper()}/{prefix}] Toplam: {total_saved} gorsel  ({time.time()-t0:.0f}s)")
    return total_saved


# ── Ana akis ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  Ek Veri Indirme")
    print("  Hedef: AI=10000  Real=10000  Deepfake=10000  Toplam=30000")
    print("=" * 65)

    grand_total = 0
    for cls, sources in PLAN.items():
        print(f"\n{'-'*55}")
        print(f"  SINIF: {cls.upper()}")
        print(f"{'-'*55}")
        for entry in sources:
            ds_id, hf_split, prefix, quotas, skip_n = entry
            max_retries = 20
            for attempt in range(max_retries):
                try:
                    n = download_source(cls, ds_id, hf_split, prefix, quotas, skip_n)
                    grand_total += n
                    # Kotalar doldu mu kontrol et
                    all_done = True
                    for sp, quota_n in quotas.items():
                        folder = BASE / sp / cls
                        existing = len(list(folder.glob(f"{prefix}_?????.jpg")))
                        if existing < quota_n:
                            all_done = False
                            break
                    if all_done:
                        break
                    print(f"  [RETRY {attempt+1}/{max_retries}] Kotalar henuz dolmadi, tekrar deneniyor...")
                    time.sleep(3)
                except Exception as e:
                    import traceback
                    print(f"  HATA ({prefix} deneme {attempt+1}): {e}")
                    traceback.print_exc()
                    time.sleep(5)

    # --- Sonuc sayimi ---
    print("\n" + "=" * 65)
    print("  SONUC:")
    overall = 0
    for cls in ("ai", "real", "deepfake"):
        class_total = 0
        for sp in ("train", "val", "test"):
            d = BASE / sp / cls
            if d.exists():
                n = len(list(d.glob("*.jpg")))
                class_total += n
        overall += class_total
        print(f"    {cls:<10}: {class_total:>6}")
    print(f"    {'TOPLAM':<10}: {overall:>6}")
    print("=" * 65)
