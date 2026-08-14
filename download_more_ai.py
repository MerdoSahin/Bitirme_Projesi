"""
ideogram-27k ZIP'ten daha fazla AI gorseli indir.
Hedef: train/ai toplam=9240, val/ai toplam=1921 (deepfake ile esit)
Duplicate onlemi: MD5 ile kontrol
"""
import os, io, time, zipfile, hashlib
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
SKIP_N   = 1500
# Hedef: toplam AI sayisi split basina (deepfake ile eslestir)
QUOTAS   = {"train": 9240, "val": 1921, "test": 1796}


def build_splits_order():
    order = []
    for sp in ("train", "val", "test"):
        target = QUOTAS[sp]
        folder = BASE / sp / "ai"
        folder.mkdir(parents=True, exist_ok=True)

        # Toplam AI gorsel sayisi (tum prefix'ler)
        total_ai = len(list(folder.glob("*.jpg")))
        if total_ai >= target:
            print(f"  {sp}: {total_ai}/{target} TAMAM")
            continue

        remaining = target - total_ai
        # ideogram3 prefix'i icin bir sonraki index
        existing_ideogram = sorted(folder.glob(f"{PREFIX}_?????.jpg"))
        idx = int(existing_ideogram[-1].stem.rsplit("_", 1)[-1]) + 1 if existing_ideogram else 0
        order.append([sp, folder, remaining, idx, 0])
        print(f"  {sp}: toplam_ai={total_ai}  kalan={remaining}  sonraki_idx={idx}")
    return order


def load_existing_hashes():
    print("Mevcut AI hash'leri yukleniyor...")
    hashes = set()
    for sp in ("train", "val", "test"):
        d = BASE / sp / "ai"
        if not d.exists():
            continue
        files = list(d.glob("*.jpg"))
        for i, f in enumerate(files):
            if i % 2000 == 0 and i > 0:
                print(f"  {i}/{len(files)}...")
            hashes.add(hashlib.md5(f.read_bytes()).hexdigest())
    print(f"  {len(hashes)} unique hash yuklendi")
    return hashes


def main():
    print("=" * 65)
    print("  AI Gorsel Tamamlama: ideogram-27k (devam)")
    print("=" * 65)

    splits_order = build_splits_order()
    if not splits_order:
        print("Tum kotalar dolu.")
        return

    # effective_skip: ideogram3 dosyalarinin toplam sayisi + baz skip
    total_ideogram3 = sum(
        len(list((BASE / sp / "ai").glob(f"{PREFIX}_?????.jpg")))
        for sp in ("train", "val", "test")
    )
    effective_skip = SKIP_N + total_ideogram3
    print(f"Etkin skip: {effective_skip} (base={SKIP_N} + ideogram3_mevcut={total_ideogram3})")

    existing_hashes = load_existing_hashes()

    print(f"\nZIP kontrol ediliyor...")
    t0 = time.time()
    try:
        zip_path = hf_hub_download(REPO, ZIP_FILE, repo_type="dataset")
    except Exception as e:
        print(f"ZIP hatasi: {e}")
        return
    print(f"ZIP hazir ({time.time()-t0:.0f}s)")

    si = 0
    total_saved = 0
    global_idx = 0
    t0 = time.time()

    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = sorted([
            n for n in zf.namelist()
            if n.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ])
        print(f"ZIP: {len(all_names)} gorsel")

        for name in all_names:
            if si >= len(splits_order):
                break

            if global_idx < effective_skip:
                global_idx += 1
                if global_idx % 2000 == 0:
                    print(f"  skip {global_idx}/{effective_skip}...")
                continue
            global_idx += 1

            try:
                with zf.open(name) as f:
                    raw = f.read()
                h = hashlib.md5(raw).hexdigest()
                if h in existing_hashes:
                    continue
                existing_hashes.add(h)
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

            if splits_order[si][4] % 200 == 0:
                elapsed = time.time() - t0
                print(f"  [{sp}] {splits_order[si][4]}/{quota}  ({elapsed:.0f}s)")

            if splits_order[si][4] >= quota:
                print(f"  [{sp}] TAMAMLANDI: {quota}")
                si += 1

    elapsed = time.time() - t0
    print(f"\nToplam: {total_saved} gorsel  ({elapsed:.0f}s)")
    print("\nSONUC:")
    for sp in ("train", "val", "test"):
        d = BASE / sp / "ai"
        n = len(list(d.glob("*.jpg"))) if d.exists() else 0
        print(f"  {sp}/ai: {n}")


if __name__ == "__main__":
    main()
