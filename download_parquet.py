"""
Parquet dosyalarini dogrudan indirip gorsel kaydeder.
datasets streaming yerine hf_hub_download + pyarrow kullanir.
Cok daha guvenilir ve hizli.
"""
import os, io, time
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['HF_DATASETS_DISABLE_PROGRESS_BARS'] = '1'

from pathlib import Path
from PIL import Image, UnidentifiedImageError
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

BASE     = Path("data/processed")
MIN_SIZE = 64

# ---- Hedefler ---------------------------------------------------------------
# Deepfake: 12957 (train=9240, val=1921, test=1796)
# AI hedef: ~12957  -> +7287 gerekli (train: 5124, val: 1098, test: 1065)
# Real hedef: ~12957 -> +7107 gerekli (train: 4980, val: 1063, test: 1064)
# -----------------------------------------------------------------------------

PLAN = {
    "ai": [
        {
            "repo":    "bitmind/ideogram-27k",
            "prefix":  "ideogram3",
            "quotas":  {"train": 5124, "val": 1098, "test": 1065},
            "skip":    1500,   # ilk 1500 zaten onceki modelde kullanildi
        },
    ],
    "real": [
        {
            "repo":    "bitmind/bm-real",
            "prefix":  "bmreal",
            "quotas":  {"train": 4980, "val": 1063, "test": 1064},
            "skip":    0,
        },
        {
            "repo":    "bitmind/ffhq-256_training_untransformed_faces",
            "prefix":  "ffhq2_real",
            "quotas":  {"train": 0, "val": 0, "test": 0},  # bmreal yeterliyse bos
            "skip":    0,
        },
    ],
}


def next_index(folder: Path, prefix: str) -> int:
    existing = sorted(folder.glob(f"{prefix}_?????.jpg"))
    if not existing:
        return 0
    return int(existing[-1].stem.rsplit("_", 1)[-1]) + 1


def get_parquet_files(repo: str) -> list:
    """Repo'daki train parquet dosyalarini listele."""
    try:
        all_files = list(list_repo_files(repo, repo_type="dataset"))
        parquets = sorted([f for f in all_files if "train" in f and f.endswith(".parquet")])
        if not parquets:
            parquets = sorted([f for f in all_files if f.endswith(".parquet")])
        return parquets
    except Exception as e:
        print(f"  Dosya listesi alinamadi: {e}")
        return []


def download_class(cls: str, entry: dict):
    repo    = entry["repo"]
    prefix  = entry["prefix"]
    quotas  = entry["quotas"]
    skip_n  = entry["skip"]

    if all(v == 0 for v in quotas.values()):
        print(f"  [{cls}/{prefix}] Kota sifir, atlaniyor.")
        return 0

    # Splits planlama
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
            print(f"    {sp}: {existing_count}/{n} TAMAM")
            continue
        remaining = n - existing_count
        idx = int(existing[-1].stem.rsplit("_", 1)[-1]) + 1 if existing else 0
        splits_order.append([sp, folder, remaining, idx, 0])
        print(f"    {sp}: mevcut={existing_count}  kalan={remaining}  idx={idx}")

    if not splits_order:
        print(f"  [{cls}/{prefix}] Tum kotalar dolu.")
        return 0

    # Parquet dosyalarini bul
    print(f"\n  [{cls}/{prefix}] {repo} parquet dosyalari aliniyor...")
    parquet_files = get_parquet_files(repo)
    if not parquet_files:
        print("  Parquet bulunamadi!")
        return 0
    print(f"  {len(parquet_files)} parquet shard bulundu")

    total_saved = 0
    si          = 0
    global_idx  = 0   # tum dataset'teki konum (skip icin)
    t0          = time.time()

    for pf_path in parquet_files:
        if si >= len(splits_order):
            break

        # Parquet'i indir
        print(f"  Indiriliyor: {pf_path}")
        try:
            local = hf_hub_download(repo, pf_path, repo_type="dataset")
        except Exception as e:
            print(f"  Indirme hatasi {pf_path}: {e}")
            continue

        # Parquet'i oku
        try:
            table = pq.read_table(local)
        except Exception as e:
            print(f"  Okuma hatasi {pf_path}: {e}")
            continue

        col = None
        for name in ("image", "img", "jpg", "bytes"):
            if name in table.column_names:
                col = name
                break
        if col is None:
            print(f"  Gorsel kolonu bulunamadi. Kolonlar: {table.column_names}")
            continue

        print(f"  {pf_path}: {table.num_rows} satir, kolon='{col}'")

        for row_idx in range(table.num_rows):
            if si >= len(splits_order):
                break

            # Skip
            if global_idx < skip_n:
                global_idx += 1
                continue
            global_idx += 1

            # Gorsel al
            try:
                cell = table[col][row_idx].as_py()
                if cell is None:
                    continue
                if isinstance(cell, dict):
                    raw = cell.get("bytes") or cell.get("path")
                else:
                    raw = cell

                if isinstance(raw, bytes):
                    img = Image.open(io.BytesIO(raw)).convert("RGB")
                elif isinstance(raw, str):
                    continue
                else:
                    continue

                if img.width < MIN_SIZE or img.height < MIN_SIZE:
                    continue
            except Exception:
                continue

            # Kaydet
            sp, folder, quota, next_idx, saved = splits_order[si]
            fname = folder / f"{prefix}_{next_idx:05d}.jpg"
            img.save(fname, "JPEG", quality=92)
            splits_order[si][3] += 1
            splits_order[si][4] += 1
            total_saved += 1

            if splits_order[si][4] % 500 == 0:
                elapsed = time.time() - t0
                print(f"    [{sp}] {splits_order[si][4]}/{quota}  ({elapsed:.0f}s)")

            if splits_order[si][4] >= quota:
                print(f"    [{sp}] TAMAMLANDI: {quota} gorsel")
                si += 1

        print(f"  {pf_path} islendi. Toplam kaydedilen: {total_saved}")

    elapsed = time.time() - t0
    print(f"\n  [{cls}/{prefix}] Toplam: {total_saved} gorsel  ({elapsed:.0f}s)")
    return total_saved


if __name__ == "__main__":
    print("=" * 65)
    print("  Parquet Tabanli Veri Indirme")
    print("=" * 65)

    grand_total = 0
    for cls, sources in PLAN.items():
        print(f"\n{'='*55}")
        print(f"  SINIF: {cls.upper()}")
        for entry in sources:
            if all(v == 0 for v in entry["quotas"].values()):
                continue
            print(f"\n  [{cls}/{entry['prefix']}] {entry['repo']}")
            try:
                n = download_class(cls, entry)
                grand_total += n
            except Exception as e:
                import traceback
                print(f"  HATA: {e}")
                traceback.print_exc()

    print("\n" + "=" * 65)
    print("  SONUC:")
    for cls in ("ai", "real", "deepfake"):
        t = 0
        for sp in ("train", "val", "test"):
            d = BASE / sp / cls
            if d.exists():
                t += len(list(d.glob("*.jpg")))
        print(f"    {cls:<10}: {t:>6}")
    print("=" * 65)
