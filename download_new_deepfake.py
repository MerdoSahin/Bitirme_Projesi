"""
Yeni deepfake gorsel veri seti indirme.
Amac: Deepfake sinifini AI gorselleriyle dengede tutmak.

Kaynaklar:
  1. Hemg/deepfake-and-real-images   - ~95K deepfake (label=1), 5 shard
  2. JamieWithofs/Deepfake-and-real-images  - ~10K deepfake (label=1), 5 shard

Hedef: train=2500, val=500, test=500  (toplam 3500)
       camera_real ve new_ai ile eklenen miktarla denge korunur
Prefix: new_deepfake
"""
import os, io, time, hashlib, warnings
warnings.filterwarnings("ignore")
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['HF_DATASETS_DISABLE_PROGRESS_BARS'] = '1'

from pathlib import Path
from PIL import Image, UnidentifiedImageError

BASE     = Path("data/processed")
PREFIX   = "new_deepfake"
MIN_SIZE = 64
QUOTAS   = {"train": 2500, "val": 500, "test": 500}
DEEPFAKE_LABEL = 1  # Hemg ve JamieWithofs datasetlerinde label=1 → deepfake


def next_index(folder: Path, prefix: str) -> int:
    existing = sorted(folder.glob(f"{prefix}_?????.jpg"))
    if not existing:
        return 0
    return int(existing[-1].stem.rsplit("_", 1)[-1]) + 1


def load_hashes() -> set:
    print("Mevcut deepfake gorsel hash'leri yukleniyor...")
    hashes = set()
    for sp in ("train", "val", "test"):
        d = BASE / sp / "deepfake"
        if not d.exists():
            continue
        for f in d.glob("*.jpg"):
            hashes.add(hashlib.md5(f.read_bytes()).hexdigest())
    print(f"  {len(hashes)} mevcut gorsel hash'i yuklendi")
    return hashes


def build_state():
    state = {}
    for sp, quota in QUOTAS.items():
        folder = BASE / sp / "deepfake"
        folder.mkdir(parents=True, exist_ok=True)
        existing = len(list(folder.glob(f"{PREFIX}_?????.jpg")))
        remaining = max(0, quota - existing)
        state[sp] = {
            "folder": folder,
            "quota": quota,
            "saved": 0,
            "remaining": remaining,
            "next_idx": next_index(folder, PREFIX),
        }
        print(f"  {sp}: mevcut={existing}  hedef={quota}  kalan={remaining}")
    return state


def save_image(img: Image.Image, folder: Path, idx: int) -> Path:
    path = folder / f"{PREFIX}_{idx:05d}.jpg"
    img.save(path, "JPEG", quality=90)
    return path


def get_current_split(state):
    for sp in ("train", "val", "test"):
        if state[sp]["remaining"] > 0:
            return sp
    return None


def process_image_bytes(raw: bytes, min_size: int = MIN_SIZE):
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if img.width < min_size or img.height < min_size:
            return None
        return img
    except (UnidentifiedImageError, Exception):
        return None


def download_parquet_repo(state, hashes, repo: str, label: str, deepfake_label: int = 1):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    print(f"\n{label} indiriliyor ({repo}, deepfake_label={deepfake_label})...")
    saved = 0

    try:
        all_files = list(list_repo_files(repo, repo_type="dataset"))
        parquets  = sorted([f for f in all_files if f.endswith(".parquet")])
        print(f"  {len(parquets)} parquet shard bulundu")
    except Exception as e:
        print(f"  Dosya listesi alinamadi: {e}")
        return 0

    for shard_i, pf in enumerate(parquets):
        sp = get_current_split(state)
        if sp is None:
            break
        print(f"  Shard {shard_i+1}/{len(parquets)}: {pf}")
        try:
            local = hf_hub_download(repo, pf, repo_type="dataset")
            table = pq.read_table(local)
        except Exception as e:
            print(f"    Atlandi: {e}")
            continue

        has_label = "label" in table.column_names
        col = next((c for c in ("image", "img", "bytes", "jpg")
                    if c in table.column_names), None)
        if col is None:
            print(f"    Gorsel sutunu bulunamadi. Sutunlar: {table.column_names}")
            continue

        print(f"    {table.num_rows} satir, sutun='{col}', label_sutunu={has_label}")

        for row_idx in range(table.num_rows):
            sp = get_current_split(state)
            if sp is None:
                break

            try:
                # Label filtresi: sadece deepfake orneklerini al
                if has_label:
                    lbl = table["label"][row_idx].as_py()
                    if isinstance(lbl, int) and lbl != deepfake_label:
                        continue
                    if isinstance(lbl, str) and lbl.lower() not in ("fake", "deepfake", "1"):
                        continue

                cell = table[col][row_idx].as_py()
                if cell is None:
                    continue
                raw = cell.get("bytes") if isinstance(cell, dict) else cell
                if not isinstance(raw, bytes):
                    continue
                img = process_image_bytes(raw)
                if img is None:
                    continue
                h = hashlib.md5(raw).hexdigest()
                if h in hashes:
                    continue
                hashes.add(h)
            except Exception:
                continue

            st = state[sp]
            save_image(img, st["folder"], st["next_idx"])
            st["next_idx"]  += 1
            st["saved"]     += 1
            st["remaining"] -= 1
            saved += 1

            if saved % 200 == 0:
                print(f"  {saved} gorsel kaydedildi "
                      f"(train:{state['train']['saved']} "
                      f"val:{state['val']['saved']} "
                      f"test:{state['test']['saved']})")

    print(f"  {label} - toplam {saved} gorsel eklendi")
    return saved


def main():
    print("=" * 65)
    print("  Yeni Deepfake Gorsel Indirme")
    print(f"  Hedef: train={QUOTAS['train']}  val={QUOTAS['val']}  test={QUOTAS['test']}")
    print("=" * 65)
    print("\nMevcut veri seti dengesi:")
    for sp in ("train", "val", "test"):
        for cls in ("real", "ai", "deepfake"):
            cnt = len(list((BASE / sp / cls).glob("*.jpg"))) if (BASE / sp / cls).exists() else 0
            print(f"  {sp}/{cls}: {cnt}")
    print()

    state = build_state()
    if get_current_split(state) is None:
        print("\nTum kotalar zaten dolu, indirmeye gerek yok.")
        return

    hashes = load_hashes()
    t0 = time.time()
    total = 0

    # Kaynak 1: Hemg/deepfake-and-real-images (~95K deepfake, label=1)
    if get_current_split(state) is not None:
        total += download_parquet_repo(
            state, hashes,
            repo="Hemg/deepfake-and-real-images",
            label="[1/2] Hemg/deepfake-and-real-images",
            deepfake_label=1
        )

    # Kaynak 2: JamieWithofs ek kaynak (gerekirse)
    if get_current_split(state) is not None:
        total += download_parquet_repo(
            state, hashes,
            repo="JamieWithofs/Deepfake-and-real-images",
            label="[2/2] JamieWithofs/Deepfake-and-real-images",
            deepfake_label=1
        )

    elapsed = time.time() - t0
    print(f"\n{'='*65}")
    print(f"TAMAMLANDI: {total} gorsel  ({elapsed:.0f}s)")
    print("SONUC:")
    for sp in ("train", "val", "test"):
        folder = BASE / sp / "deepfake"
        total_in_folder = len(list(folder.glob("*.jpg"))) if folder.exists() else 0
        new_added = state[sp]["saved"]
        print(f"  {sp}/deepfake: {total_in_folder} gorsel  ({new_added} yeni eklendi)")
    print(f"{'='*65}")
    print("\nNot: Egitim icin hazir. 'python main.py --mode train' ile baslat.")


if __name__ == "__main__":
    main()
