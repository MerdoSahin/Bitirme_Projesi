"""
Download and integrate new training data:
  - UTKFace (real, in-the-wild) -> data/processed/train/real/
  - FFHQ-FaceFusion-10k (face-swap deepfakes) -> data/processed/train/deepfake/
"""
import os, zipfile, shutil, random
from pathlib import Path

os.environ['KAGGLE_USERNAME'] = 'mertcanahn'
os.environ['KAGGLE_KEY'] = 'KGAT_4ffa1febccc1375f2e67a5b436b653a2'
import kaggle
kaggle.api.authenticate()

TRAIN = Path('data/processed/train')
TMP   = Path('_tmp_integrate')
TMP.mkdir(exist_ok=True)

# ─── Config ──────────────────────────────────────────────────────────────────
UTK_TARGET  = 2000   # real images to add
FF_TARGET   = 3000   # deepfake images to add
# ─────────────────────────────────────────────────────────────────────────────

def count(cls):
    return len(list((TRAIN / cls).glob('*')))

print('Mevcut veri sayisi:')
for c in ('real','ai','deepfake'):
    print(f'  {c}: {count(c)}')
print()

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — UTKFace (real)
# ═══════════════════════════════════════════════════════════════════════════════
print('=== PHASE 1: UTKFace (real) ===')

utk_zip_path = TMP / 'utkface-new.zip'

# Reuse already-downloaded zip if present
PROBE_ZIP = Path('_tmp_kaggle_probe/jangedoo_utkface-new/utkface-new.zip')
if PROBE_ZIP.exists():
    print(f'  Mevcut zip kullaniliyor: {PROBE_ZIP}')
    utk_zip_path = PROBE_ZIP
else:
    print('  UTKFace indiriliyor (347 MB)...')
    kaggle.api.dataset_download_files(
        'jangedoo/utkface-new', path=str(TMP), quiet=False
    )
    utk_zip_path = TMP / 'utkface-new.zip'

print(f'  Zip: {utk_zip_path} ({utk_zip_path.stat().st_size // 1024 // 1024} MB)')

print('  Gorseller cikartiliyor...')
real_dest = TRAIN / 'real'
added_real = 0

with zipfile.ZipFile(utk_zip_path) as z:
    img_entries = [e for e in z.namelist()
                   if e.startswith('UTKFace/') and e.lower().endswith(('.jpg', '.jpeg', '.png'))
                   and not e.endswith('/')]
    print(f'  Zip icinde {len(img_entries)} gorsel bulundu')
    random.seed(42)
    random.shuffle(img_entries)
    for entry in img_entries:
        if added_real >= UTK_TARGET:
            break
        fname = f'utk_{Path(entry).name}'
        dest = real_dest / fname
        if dest.exists():
            continue
        data = z.read(entry)
        dest.write_bytes(data)
        added_real += 1
        if added_real % 200 == 0:
            print(f'    {added_real}/{UTK_TARGET} eklendi')

print(f'  Eklendi: {added_real} gorsel  |  Toplam real: {count("real")}')
print()

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — FFHQ-FaceFusion (face-swap deepfakes)
# ═══════════════════════════════════════════════════════════════════════════════
print('=== PHASE 2: FFHQ-FaceFusion-10k (deepfake) ===')

ff_dir  = TMP / 'facefusion'
ff_dir.mkdir(exist_ok=True)
ff_zip  = ff_dir / 'ffhq-facefusion-10k.zip'

print('  FaceFusion indiriliyor (~8.3 GB, bu uzun surebilir)...')
kaggle.api.dataset_download_files(
    'lukaslechovic/ffhq-facefusion-10k', path=str(ff_dir), quiet=False
)

print(f'  Zip: {ff_zip} ({ff_zip.stat().st_size // 1024 // 1024} MB)')
print('  Gorseller cikartiliyor...')

df_dest = TRAIN / 'deepfake'
added_df = 0

with zipfile.ZipFile(ff_zip) as z:
    fake_entries = [e for e in z.namelist()
                    if 'fake/' in e and e.lower().endswith(('.jpg', '.jpeg', '.png'))
                    and not e.endswith('/')]
    print(f'  Zip icinde {len(fake_entries)} fake gorsel bulundu')
    random.seed(42)
    random.shuffle(fake_entries)
    for entry in fake_entries:
        if added_df >= FF_TARGET:
            break
        fname = f'ff_{Path(entry).name}'
        dest = df_dest / fname
        if dest.exists():
            continue
        data = z.read(entry)
        dest.write_bytes(data)
        added_df += 1
        if added_df % 300 == 0:
            print(f'    {added_df}/{FF_TARGET} eklendi')

print(f'  Eklendi: {added_df} gorsel  |  Toplam deepfake: {count("deepfake")}')
print()

# ═══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
print('=== FINAL VERI SAYISI ===')
for c in ('real', 'ai', 'deepfake'):
    print(f'  {c}: {count(c)}')

# Cleanup tmp (FaceFusion zip = 8.3 GB, disk yer acinceye kac)
print('\nTmp klasoru temizleniyor...')
shutil.rmtree(str(TMP), ignore_errors=True)
print('Bitti.')
