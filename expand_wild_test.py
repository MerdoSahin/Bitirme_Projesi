"""
Wild test setini genislet — SADECE egitimde hic kullanilmayan kaynaklardan.
Hedef: her sinifa +3000 gorsel (toplam 4000'er)

Kaynaklar (egitim setinde YOK):
  real     : ashwingupta3012/human-faces  (cesitli gercek yuz fotograflari)
  ai       : sentry07/the-people-of-sdxl  (Stable Diffusion XL — StyleGAN2 degil)
  deepfake : manjilkarki/deepfake-and-real-faces  (farkli deepfake yontemi)
"""
import os, zipfile, random, shutil
from pathlib import Path

os.environ['KAGGLE_USERNAME'] = 'mertcanahn'
os.environ['KAGGLE_KEY']      = 'KGAT_4ffa1febccc1375f2e67a5b436b653a2'
import kaggle
kaggle.api.authenticate()

WILD   = Path('data/wild_test')
TMP    = Path('_tmp_wild')
TMP.mkdir(exist_ok=True)
ADD    = 3000

def count_cls(cls):
    return sum(1 for f in (WILD / cls).iterdir()
               if f.suffix.lower() in ('.jpg', '.jpeg', '.png'))

def report():
    for c in ('real', 'ai', 'deepfake'):
        print(f'  {c}: {count_cls(c)}')

print('=== MEVCUT WILD TEST ===')
report()

# ─── REAL: ashwingupta3012/human-faces ────────────────────────────────────────
print(f'\n=== REAL: +{ADD} gorsel (human-faces) ===')
real_dir = TMP / 'real'
real_dir.mkdir(exist_ok=True)
existing = {f.name for f in (WILD / 'real').iterdir()}

print('  Indiriliyor...')
try:
    kaggle.api.dataset_download_files('ashwingupta3012/human-faces',
                                       path=str(real_dir), quiet=False)
except Exception as e:
    print(f'  HATA: {e}')
    print('  Yedek kaynak deneniyor: hereisburak/onlyfaces')
    try:
        kaggle.api.dataset_download_files('hereisburak/onlyfaces',
                                           path=str(real_dir), quiet=False)
    except Exception as e2:
        print(f'  Yedek de basarisiz: {e2}')

zips = sorted(real_dir.glob('*.zip'), key=lambda x: x.stat().st_size, reverse=True)
added_real = 0
if zips:
    with zipfile.ZipFile(zips[0]) as z:
        entries = [e for e in z.namelist()
                   if e.lower().endswith(('.jpg', '.jpeg', '.png'))
                   and not e.endswith('/')]
        print(f'  Zip icinde {len(entries)} gorsel')
        random.seed(77)
        random.shuffle(entries)
        for e in entries:
            if added_real >= ADD:
                break
            fname = f'wild_real_{Path(e).name}'
            if fname in existing or (WILD / 'real' / fname).exists():
                continue
            dest = WILD / 'real' / fname
            dest.write_bytes(z.read(e))
            existing.add(fname)
            added_real += 1
print(f'  Eklendi: {added_real}  |  real: {count_cls("real")}')

# ─── AI: Stable Diffusion XL ──────────────────────────────────────────────────
print(f'\n=== AI: +{ADD} gorsel (Stable Diffusion XL) ===')
ai_dir = TMP / 'ai'
ai_dir.mkdir(exist_ok=True)
existing_ai = {f.name for f in (WILD / 'ai').iterdir()}

print('  Indiriliyor...')
try:
    kaggle.api.dataset_download_files('sentry07/the-people-of-sdxl',
                                       path=str(ai_dir), quiet=False)
except Exception as e:
    print(f'  HATA: {e}')
    print('  Yedek: defne-ozan/ai-face-dataset deneniyor')
    try:
        kaggle.api.dataset_download_files('defne-ozan/ai-face-dataset',
                                           path=str(ai_dir), quiet=False)
    except Exception as e2:
        print(f'  HATA: {e2}')
        print('  Yedek 2: birdy657/aig-or-real-face-images deneniyor')
        try:
            kaggle.api.dataset_download_files('birdy657/aig-or-real-face-images',
                                               path=str(ai_dir), quiet=False)
        except Exception as e3:
            print(f'  Tum kaynaklar basarisiz: {e3}')

zips = sorted(ai_dir.glob('*.zip'), key=lambda x: x.stat().st_size, reverse=True)
added_ai = 0
if zips:
    with zipfile.ZipFile(zips[0]) as z:
        # AI gorsel iceren klasorleri bul
        all_entries = [e for e in z.namelist()
                       if e.lower().endswith(('.jpg', '.jpeg', '.png'))
                       and not e.endswith('/')]
        # "fake", "ai", "generated", "synthetic" klasorlerini tercih et
        ai_entries = [e for e in all_entries
                      if any(k in e.lower() for k in
                             ['fake', 'ai', 'generated', 'synthetic', 'sdxl', 'sd'])]
        if len(ai_entries) < ADD:
            ai_entries = all_entries  # yoksa hepsini kullan
        print(f'  Zip icinde {len(ai_entries)} AI gorsel')
        random.seed(77)
        random.shuffle(ai_entries)
        for e in ai_entries:
            if added_ai >= ADD:
                break
            fname = f'wild_ai_{Path(e).name}'
            if fname in existing_ai or (WILD / 'ai' / fname).exists():
                continue
            dest = WILD / 'ai' / fname
            dest.write_bytes(z.read(e))
            existing_ai.add(fname)
            added_ai += 1
print(f'  Eklendi: {added_ai}  |  ai: {count_cls("ai")}')

# ─── DEEPFAKE: manjilkarki/deepfake-and-real-faces ────────────────────────────
print(f'\n=== DEEPFAKE: +{ADD} gorsel (yeni deepfake dataseti) ===')
df_dir = TMP / 'df'
df_dir.mkdir(exist_ok=True)
existing_df = {f.name for f in (WILD / 'deepfake').iterdir()}

print('  Indiriliyor...')
try:
    kaggle.api.dataset_download_files('manjilkarki/deepfake-and-real-faces',
                                       path=str(df_dir), quiet=False)
except Exception as e:
    print(f'  HATA: {e}')
    print('  Yedek: dagnelies/deepfake-faces deneniyor')
    try:
        kaggle.api.dataset_download_files('dagnelies/deepfake-faces',
                                           path=str(df_dir), quiet=False)
    except Exception as e2:
        print(f'  Yedek de basarisiz: {e2}')

zips = sorted(df_dir.glob('*.zip'), key=lambda x: x.stat().st_size, reverse=True)
added_df = 0
if zips:
    with zipfile.ZipFile(zips[0]) as z:
        all_entries = [e for e in z.namelist()
                       if e.lower().endswith(('.jpg', '.jpeg', '.png'))
                       and not e.endswith('/')]
        # Deepfake klasorlerini tercih et
        df_entries = [e for e in all_entries
                      if any(k in e.lower() for k in
                             ['fake', 'deepfake', 'manipulated', 'forged'])]
        if len(df_entries) < ADD:
            df_entries = all_entries
        print(f'  Zip icinde {len(df_entries)} deepfake gorsel')
        random.seed(77)
        random.shuffle(df_entries)
        for e in df_entries:
            if added_df >= ADD:
                break
            fname = f'wild_df_{Path(e).name}'
            if fname in existing_df or (WILD / 'deepfake' / fname).exists():
                continue
            dest = WILD / 'deepfake' / fname
            dest.write_bytes(z.read(e))
            existing_df.add(fname)
            added_df += 1
print(f'  Eklendi: {added_df}  |  deepfake: {count_cls("deepfake")}')

# ─── FINAL ────────────────────────────────────────────────────────────────────
print('\n=== FINAL WILD TEST ===')
report()
print('\nTmp temizleniyor...')
shutil.rmtree(str(TMP), ignore_errors=True)
print('Bitti.')
