"""
Veri setini yeniden dengele:
  1. FaceFusion gorsellerini kaldir (ff_*.jpg)
  2. LFW (in-the-wild real) indir -> real/
  3. deepfake-face-images (non-FFHQ deepfake) indir -> deepfake/
  4. AI-generated-faces-high-quality indir -> ai/
  Hedef: her sinif ~15,800
"""
import os, zipfile, random, shutil
from pathlib import Path

os.environ['KAGGLE_USERNAME'] = 'mertcanahn'
os.environ['KAGGLE_KEY']      = 'KGAT_4ffa1febccc1375f2e67a5b436b653a2'
import kaggle
kaggle.api.authenticate()

TRAIN  = Path('data/processed/train')
TMP    = Path('_tmp_rebalance')
TMP.mkdir(exist_ok=True)

TARGET = 15800

def count(cls):
    return sum(1 for f in (TRAIN / cls).iterdir()
               if f.suffix.lower() in ('.jpg','.jpeg','.png'))

def report():
    for c in ('real','ai','deepfake'):
        print(f'  {c}: {count(c)}')

# ─── ADIM 0: Mevcut durum ─────────────────────────────────────────────────
print('=== MEVCUT VERİ ===')
report()

# ─── ADIM 1: FaceFusion gorsellerini sil ──────────────────────────────────
print('\n=== ADIM 1: FaceFusion gorselleri siliniyor ===')
ff_files = list((TRAIN / 'deepfake').glob('ff_*.jpg'))
for f in ff_files:
    f.unlink()
print(f'  Silindi: {len(ff_files)} gorsel  |  deepfake: {count("deepfake")}')

# ─── ADIM 2: LFW (real) ───────────────────────────────────────────────────
print('\n=== ADIM 2: LFW indir (real) ===')
lfw_dir = TMP / 'lfw'
lfw_dir.mkdir(exist_ok=True)
real_need = TARGET - count('real')
print(f'  Ihtiyac: {real_need} gorsel')

if real_need > 0:
    print('  LFW indiriliyor (118 MB)...')
    kaggle.api.dataset_download_files('jessicali9530/lfw-dataset',
                                       path=str(lfw_dir), quiet=False)
    zips = list(lfw_dir.glob('*.zip'))
    added_real = 0
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            img_entries = [e for e in z.namelist()
                           if e.lower().endswith(('.jpg','.jpeg','.png'))
                           and not e.endswith('/')]
            print(f'  Zip icinde {len(img_entries)} gorsel')
            random.seed(42)
            random.shuffle(img_entries)
            for entry in img_entries:
                if added_real >= real_need:
                    break
                fname = f'lfw_{Path(entry).name}'
                dest  = TRAIN / 'real' / fname
                if dest.exists():
                    continue
                dest.write_bytes(z.read(entry))
                added_real += 1
    print(f'  Eklendi: {added_real}  |  real: {count("real")}')

# ─── ADIM 3: deepfake-face-images ─────────────────────────────────────────
print('\n=== ADIM 3: deepfake-face-images indir ===')
df_dir = TMP / 'deepfake'
df_dir.mkdir(exist_ok=True)
df_need = TARGET - count('deepfake')
print(f'  Ihtiyac: {df_need} gorsel')

if df_need > 0:
    print('  deepfake-face-images indiriliyor (256 MB)...')
    kaggle.api.dataset_download_files('kshitizbhargava/deepfake-face-images',
                                       path=str(df_dir), quiet=False)
    zips = list(df_dir.glob('*.zip'))
    added_df = 0
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            # 'Final Dataset/Fake/*.jpg'
            img_entries = [e for e in z.namelist()
                           if 'Fake' in e and
                           e.lower().endswith(('.jpg','.jpeg','.png'))
                           and not e.endswith('/')]
            print(f'  Zip icinde {len(img_entries)} fake gorsel')
            random.seed(42)
            random.shuffle(img_entries)
            for entry in img_entries:
                if added_df >= df_need:
                    break
                fname = f'kdf_{Path(entry).name}'
                dest  = TRAIN / 'deepfake' / fname
                if dest.exists():
                    continue
                dest.write_bytes(z.read(entry))
                added_df += 1
                if added_df % 500 == 0:
                    print(f'    {added_df}/{df_need}')
    print(f'  Eklendi: {added_df}  |  deepfake: {count("deepfake")}')

# ─── ADIM 4: AI-generated faces ───────────────────────────────────────────
print('\n=== ADIM 4: AI-generated-faces indir ===')
ai_dir = TMP / 'ai'
ai_dir.mkdir(exist_ok=True)
ai_need = TARGET - count('ai')
print(f'  Ihtiyac: {ai_need} gorsel')

if ai_need > 0:
    print('  AI-generated-faces indiriliyor (116 MB)...')
    kaggle.api.dataset_download_files(
        'shahzaibshazoo/detect-ai-generated-faces-high-quality-dataset',
        path=str(ai_dir), quiet=False)
    zips = list(ai_dir.glob('*.zip'))
    added_ai = 0
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            # 'AI-face-detection-Dataset/AI/*.jpg'
            img_entries = [e for e in z.namelist()
                           if '/AI/' in e and
                           e.lower().endswith(('.jpg','.jpeg','.png'))
                           and not e.endswith('/')]
            print(f'  Zip icinde {len(img_entries)} AI gorsel')
            random.seed(42)
            random.shuffle(img_entries)
            for entry in img_entries:
                if added_ai >= ai_need:
                    break
                fname = f'aidet_{Path(entry).name}'
                dest  = TRAIN / 'ai' / fname
                if dest.exists():
                    continue
                dest.write_bytes(z.read(entry))
                added_ai += 1
    print(f'  Eklendi: {added_ai}  |  ai: {count("ai")}')

# ─── FINAL ────────────────────────────────────────────────────────────────
print('\n=== FINAL VERI ===')
report()

print('\nTmp temizleniyor...')
shutil.rmtree(str(TMP), ignore_errors=True)
print('Bitti.')
