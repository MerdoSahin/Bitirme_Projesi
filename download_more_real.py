"""
ffhq-256_training_untransformed_faces -> real/ffhq2_real_
Hedef: train=3245, val=947, test=1074  (toplam 5266)
Duplicate onlemi: kaydetmeden once MD5 ile kontrol
"""
import os, io, time, hashlib
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from pathlib import Path
from PIL import Image
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from collections import defaultdict

BASE     = Path("data/processed")
MIN_SIZE = 64
REPO     = "bitmind/ffhq-256_training_untransformed_faces"
PREFIX   = "ffhq2_real"
SKIP_N   = 1000   # ilk 1000 onceki modelde kullanildi
QUOTAS   = {"train": 3245, "val": 947, "test": 1074}


def build_splits_order():
    order = []
    for sp in ("train", "val", "test"):
        n = QUOTAS[sp]
        folder = BASE / sp / "real"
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


def load_existing_hashes():
    """Tum real klasorundeki gorsellerin MD5'ini yukle (duplicate onlemi)."""
    print("Mevcut real hash'leri yukleniyor...")
    hashes = set()
    for sp in ("train", "val", "test"):
        d = BASE / sp / "real"
        if not d.exists():
            continue
        files = list(d.glob("*.jpg"))
        for i, f in enumerate(files):
            if i % 1000 == 0 and i > 0:
                print(f"  {i}/{len(files)} hash yuklendi...")
            hashes.add(hashlib.md5(f.read_bytes()).hexdigest())
    print(f"  {len(hashes)} unique gorsel hash yuklendi")
    return hashes


def get_parquet_files():
    try:
        all_files = list(list_repo_files(REPO, repo_type="dataset"))
        parquets = sorted([f for f in all_files if f.endswith(".parquet")])
        return parquets
    except Exception as e:
        print(f"Dosya listesi alinamadi: {e}")
        return []


def main():
    print("=" * 65)
    print("  Real Gorsel Tamamlama: ffhq-256")
    print("=" * 65)

    splits_order = build_splits_order()
    if not splits_order:
        print("Tum kotalar dolu.")
        return

    total_existing = sum(
        len(list((BASE / sp / "real").glob(f"{PREFIX}_?????.jpg")))
        for sp in ("train", "val", "test")
    )
    effective_skip = SKIP_N + total_existing
    print(f"Etkin skip: {effective_skip}")

    existing_hashes = load_existing_hashes()

    parquet_files = get_parquet_files()
    if not parquet_files:
        print("Parquet bulunamadi!")
        return
    print(f"{len(parquet_files)} parquet shard bulundu")

    si = 0
    total_saved = 0
    global_idx = 0
    t0 = time.time()

    for pf_path in parquet_files:
        if si >= len(splits_order):
            break

        print(f"\nIndiriliyor: {pf_path}")
        try:
            local = hf_hub_download(REPO, pf_path, repo_type="dataset")
        except Exception as e:
            print(f"  Indirme hatasi: {e}")
            continue

        try:
            table = pq.read_table(local)
        except Exception as e:
            print(f"  Okuma hatasi: {e}")
            continue

        col = None
        for name in ("image", "img", "jpg", "bytes"):
            if name in table.column_names:
                col = name
                break
        if col is None:
            print(f"  Gorsel kolonu yok. Kolonlar: {table.column_names}")
            continue

        print(f"  {table.num_rows} satir, kolon='{col}'")

        for row_idx in range(table.num_rows):
            if si >= len(splits_order):
                break

            if global_idx < effective_skip:
                global_idx += 1
                continue
            global_idx += 1

            try:
                cell = table[col][row_idx].as_py()
                if cell is None:
                    continue
                raw = cell.get("bytes") if isinstance(cell, dict) else cell
                if not isinstance(raw, bytes):
                    continue
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                if img.width < MIN_SIZE or img.height < MIN_SIZE:
                    continue
                h = hashlib.md5(raw).hexdigest()
                if h in existing_hashes:
                    continue
                existing_hashes.add(h)
            except Exception:
                continue

            sp, folder, quota, next_idx, saved = splits_order[si]
            fname = folder / f"{PREFIX}_{next_idx:05d}.jpg"
            img.save(fname, "JPEG", quality=92)
            splits_order[si][3] += 1
            splits_order[si][4] += 1
            total_saved += 1

            if splits_order[si][4] % 300 == 0:
                elapsed = time.time() - t0
                print(f"  [{sp}] {splits_order[si][4]}/{quota}  ({elapsed:.0f}s)")

            if splits_order[si][4] >= quota:
                print(f"  [{sp}] TAMAMLANDI: {quota}")
                si += 1

    elapsed = time.time() - t0
    print(f"\nToplam: {total_saved} gorsel  ({elapsed:.0f}s)")
    print("\nSONUC:")
    for sp in ("train", "val", "test"):
        d = BASE / sp / "real"
        n = len(list(d.glob("*.jpg"))) if d.exists() else 0
        print(f"  {sp}/real: {n}")


if __name__ == "__main__":
    main()
