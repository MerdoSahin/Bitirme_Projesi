"""
ideogram-27k ZIP dosyasindan gorsel indirir.
Repo: bitmind/ideogram-27k
Format: ideogram-27k.zip (tek buyuk zip)
"""
import os, io, time, zipfile
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from pathlib import Path
from PIL import Image
from huggingface_hub import hf_hub_download

BASE     = Path("data/processed")
MIN_SIZE = 64
REPO     = "bitmind/ideogram-27k"
ZIP_FILE = "ideogram-27k.zip"
PREFIX   = "ideogram3"
SKIP_N   = 1500  # ilk 1500 onceki modelde kullanildi

QUOTAS = {"train": 5124, "val": 1098, "test": 1065}


def build_splits_order():
    order = []
    for sp in ("train", "val", "test"):
        n = QUOTAS[sp]
        folder = BASE / sp / "ai"
        folder.mkdir(parents=True, exist_ok=True)
        existing = sorted(folder.glob(f"{PREFIX}_?????.jpg"))
        existing_count = len(existing)
        if existing_count >= n:
            print(f"  {sp}: {existing_count}/{n} TAMAM")
            continue
        remaining = n - existing_count
        idx = int(existing[-1].stem.rsplit("_", 1)[-1]) + 1 if existing else 0
        order.append([sp, folder, remaining, idx, 0])
        print(f"  {sp}: mevcut={existing_count}  kalan={remaining}  idx={idx}")
    return order


def main():
    print("=" * 65)
    print("  ideogram-27k ZIP Indirici")
    print("=" * 65)

    splits_order = build_splits_order()
    if not splits_order:
        print("Tum kotalar dolu, cikiliyor.")
        return

    # Toplam mevcut (skip hesabi icin)
    total_existing = sum(
        len(list((BASE / sp / "ai").glob(f"{PREFIX}_?????.jpg")))
        for sp in ("train", "val", "test")
    )
    effective_skip = SKIP_N + total_existing
    print(f"\nEtkin skip: {effective_skip} (base={SKIP_N} + existing={total_existing})")

    # ZIP'i indir (cache'e alinir, ~GB olabilir)
    print(f"\nZIP indiriliyor/kontrol ediliyor: {ZIP_FILE}")
    t0 = time.time()
    try:
        zip_path = hf_hub_download(REPO, ZIP_FILE, repo_type="dataset")
    except Exception as e:
        print(f"ZIP indirme hatasi: {e}")
        return
    print(f"ZIP hazir: {zip_path}  ({time.time()-t0:.0f}s)")

    si = 0
    total_saved = 0
    global_idx = 0
    t0 = time.time()

    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = sorted([
            n for n in zf.namelist()
            if n.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ])
        print(f"ZIP icinde {len(all_names)} gorsel bulundu")

        for name in all_names:
            if si >= len(splits_order):
                break

            if global_idx < effective_skip:
                global_idx += 1
                if global_idx % 1000 == 0:
                    print(f"  skip {global_idx}/{effective_skip}...")
                continue
            global_idx += 1

            try:
                with zf.open(name) as f:
                    raw = f.read()
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                if img.width < MIN_SIZE or img.height < MIN_SIZE:
                    continue
            except Exception:
                continue

            sp, folder, quota, next_idx, saved = splits_order[si]
            fname = folder / f"{PREFIX}_{next_idx:05d}.jpg"
            img.save(fname, "JPEG", quality=92)
            splits_order[si][3] += 1
            splits_order[si][4] += 1
            total_saved += 1

            if splits_order[si][4] % 500 == 0:
                elapsed = time.time() - t0
                print(f"  [{sp}] {splits_order[si][4]}/{quota}  ({elapsed:.0f}s)")

            if splits_order[si][4] >= quota:
                print(f"  [{sp}] TAMAMLANDI: {quota} gorsel")
                si += 1

    elapsed = time.time() - t0
    print(f"\nToplam: {total_saved} gorsel kaydedildi  ({elapsed:.0f}s)")

    # Sonuc ozeti
    print("\n--- SONUC ---")
    for sp in ("train", "val", "test"):
        d = BASE / sp / "ai"
        n = len(list(d.glob("*.jpg"))) if d.exists() else 0
        print(f"  {sp}/ai: {n}")


if __name__ == "__main__":
    main()
