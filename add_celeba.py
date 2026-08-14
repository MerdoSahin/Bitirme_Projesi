"""
CelebA ile dengeli genisletme:
  real     : +6000 CelebA (cok cesitli gercek dunya portreleri)
  ai       : +6000 (mevcut sg2_ devam + aidet_ kaynaklari)
  deepfake : +6000 (kshitizbhargava devami)

Hedef: real~24800, ai~24800, deepfake~24800
"""
import os, zipfile, random, shutil
from pathlib import Path

os.environ['KAGGLE_USERNAME'] = 'mertcanahn'
os.environ['KAGGLE_KEY']      = 'KGAT_4ffa1febccc1375f2e67a5b436b653a2'
import kaggle
kaggle.api.authenticate()

TRAIN  = Path('data/processed/train')
TMP    = Path('_tmp_celeba')
TMP.mkdir(exist_ok=True)

def count_cls(cls):
    return sum(1 for f in (TRAIN / cls).iterdir()
               if f.suffix.lower() in ('.jpg', '.jpeg', '.png'))

def report():
    for c in ('real', 'ai', 'deepfake'):
        print(f'  {c}: {count_cls(c)}')

print('=== MEVCUT DURUM ===')
report()

real_now = count_cls('real')
ai_now   = count_cls('ai')
df_now   = count_cls('deepfake')
TARGET   = max(real_now, ai_now, df_now) + 6000
print(f'\nHedef: {TARGET} (her sinif)')

# ─── REAL: CelebA ─────────────────────────────────────────────────────────────
real_need = TARGET - real_now
print(f'\n=== REAL: +{real_need} CelebA gorsel ===')

if real_need > 0:
    celeba_dir = TMP / 'celeba'
    celeba_dir.mkdir(exist_ok=True)
    existing = {f.name for f in (TRAIN / 'real').iterdir()
                if f.name.startswith('celeba_')}
    print(f'  Mevcut CelebA: {len(existing)}')
    print('  CelebA indiriliyor (~1.7 GB)...')
    kaggle.api.dataset_download_files('jessicali9530/celeba-dataset',
                                       path=str(celeba_dir), quiet=False)
    zips = list(celeba_dir.glob('*.zip'))
    added = 0
    if zips:
        # En buyuk zip dosyasini sec (img_align_celeba)
        zips.sort(key=lambda x: x.stat().st_size, reverse=True)
        with zipfile.ZipFile(zips[0]) as z:
            entries = [e for e in z.namelist()
                       if e.lower().endswith(('.jpg', '.jpeg', '.png'))
                       and not e.endswith('/')]
            print(f'  CelebA zip icinde {len(entries)} gorsel')
            random.seed(42)
            random.shuffle(entries)
            for e in entries:
                if added >= real_need:
                    break
                fname = f'celeba_{Path(e).name}'
                if fname in existing or (TRAIN / 'real' / fname).exists():
                    continue
                dest = TRAIN / 'real' / fname
                dest.write_bytes(z.read(e))
                existing.add(fname)
                added += 1
                if added % 1000 == 0:
                    print(f'    {added}/{real_need}')
    print(f'  Eklendi: {added}  |  real: {count_cls("real")}')

# ─── AI: xhlulu devami (daha fazla StyleGAN2) ─────────────────────────────────
ai_need = TARGET - count_cls('ai')
print(f'\n=== AI: +{ai_need} gorsel ===')

if ai_need > 0:
    ai_dir = TMP / 'ai2'
    ai_dir.mkdir(exist_ok=True)
    existing_ai = {f.name for f in (TRAIN / 'ai').iterdir()
                   if f.name.startswith('sg2_')}
    print('  xhlulu/140k-real-and-fake-faces indiriliyor...')
    kaggle.api.dataset_download_files('xhlulu/140k-real-and-fake-faces',
                                       path=str(ai_dir), quiet=False)
    zips = list(ai_dir.glob('*.zip'))
    added_ai = 0
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            fake_entries = [e for e in z.namelist()
                            if 'fake' in e.lower()
                            and e.lower().endswith(('.jpg', '.jpeg', '.png'))
                            and not e.endswith('/')]
            print(f'  Fake gorsel: {len(fake_entries)}')
            random.seed(123)
            random.shuffle(fake_entries)
            for e in fake_entries:
                if added_ai >= ai_need:
                    break
                fname = f'sg2_{Path(e).name}'
                if fname in existing_ai or (TRAIN / 'ai' / fname).exists():
                    continue
                dest = TRAIN / 'ai' / fname
                dest.write_bytes(z.read(e))
                existing_ai.add(fname)
                added_ai += 1
                if added_ai % 1000 == 0:
                    print(f'    {added_ai}/{ai_need}')
    print(f'  Eklendi: {added_ai}  |  ai: {count_cls("ai")}')

# ─── DEEPFAKE: kshitizbhargava devami ─────────────────────────────────────────
df_need = TARGET - count_cls('deepfake')
print(f'\n=== DEEPFAKE: +{df_need} gorsel ===')

if df_need > 0:
    df_dir = TMP / 'df2'
    df_dir.mkdir(exist_ok=True)
    existing_df = {f.name for f in (TRAIN / 'deepfake').iterdir()
                   if f.name.startswith('kdf_')}
    print('  deepfake-face-images indiriliyor...')
    kaggle.api.dataset_download_files('kshitizbhargava/deepfake-face-images',
                                       path=str(df_dir), quiet=False)
    zips = list(df_dir.glob('*.zip'))
    added_df = 0
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            fake_entries = [e for e in z.namelist()
                            if 'Fake' in e
                            and e.lower().endswith(('.jpg', '.jpeg', '.png'))
                            and not e.endswith('/')]
            print(f'  Fake gorsel: {len(fake_entries)}')
            random.seed(99)
            random.shuffle(fake_entries)
            for e in fake_entries:
                if added_df >= df_need:
                    break
                fname = f'kdf_{Path(e).name}'
                if fname in existing_df or (TRAIN / 'deepfake' / fname).exists():
                    continue
                dest = TRAIN / 'deepfake' / fname
                dest.write_bytes(z.read(e))
                existing_df.add(fname)
                added_df += 1
                if added_df % 500 == 0:
                    print(f'    {added_df}/{df_need}')
    print(f'  Eklendi: {added_df}  |  deepfake: {count_cls("deepfake")}')

# ─── FINAL ────────────────────────────────────────────────────────────────────
print('\n=== FINAL DURUM ===')
report()
print('\nTmp temizleniyor...')
shutil.rmtree(str(TMP), ignore_errors=True)
print('Bitti.')
