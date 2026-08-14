"""
Dengeli veri seti genisletme:
  real     : +3000 LFW in-the-wild         -> ~18800 (wild orani %35)
  ai       : +4725 StyleGAN2/photorealistic -> ~18800
  deepfake : +3000 ek fake                 -> ~18800

Kullanilan kaynaklar:
  real     : jessicali9530/lfw-dataset
  ai       : xhlulu/140k-real-and-fake-faces  (StyleGAN2 fake kismi)
  deepfake : kshitizbhargava/deepfake-face-images (kalan fake gorsel)
"""
import os, zipfile, random, shutil
from pathlib import Path

os.environ['KAGGLE_USERNAME'] = 'mertcanahn'
os.environ['KAGGLE_KEY']      = 'KGAT_4ffa1febccc1375f2e67a5b436b653a2'
import kaggle
kaggle.api.authenticate()

TRAIN  = Path('data/processed/train')
TMP    = Path('_tmp_expand')
TMP.mkdir(exist_ok=True)

TARGET = 18800

def count_cls(cls):
    return sum(1 for f in (TRAIN / cls).iterdir()
               if f.suffix.lower() in ('.jpg', '.jpeg', '.png'))

def report():
    for c in ('real', 'ai', 'deepfake'):
        print(f'  {c}: {count_cls(c)}')

print('=== MEVCUT DURUM ===')
report()

# ─── REAL: LFW ────────────────────────────────────────────────────────────────
real_need = TARGET - count_cls('real')
print(f'\n=== REAL: +{real_need} LFW gerekiyor ===')

if real_need > 0:
    existing_lfw = {f.name for f in (TRAIN / 'real').iterdir()
                    if f.name.startswith('lfw_')}
    print(f'  Mevcut LFW: {len(existing_lfw)}')

    lfw_dir = TMP / 'lfw'
    lfw_dir.mkdir(exist_ok=True)
    print('  LFW indiriliyor (118 MB)...')
    kaggle.api.dataset_download_files('jessicali9530/lfw-dataset',
                                       path=str(lfw_dir), quiet=False)
    zips = list(lfw_dir.glob('*.zip'))
    added = 0
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            entries = [e for e in z.namelist()
                       if e.lower().endswith(('.jpg', '.jpeg', '.png'))
                       and not e.endswith('/')]
            print(f'  Toplam LFW: {len(entries)}')
            random.seed(42)
            random.shuffle(entries)
            for e in entries:
                if added >= real_need:
                    break
                fname = f'lfw_{Path(e).name}'
                if fname in existing_lfw:
                    continue
                dest = TRAIN / 'real' / fname
                if dest.exists():
                    continue
                dest.write_bytes(z.read(e))
                existing_lfw.add(fname)
                added += 1
    print(f'  Eklendi: {added}  |  real: {count_cls("real")}')
    lfw_total = len([f for f in (TRAIN / 'real').iterdir()
                     if f.name.startswith('lfw_')])
    utk_total = len([f for f in (TRAIN / 'real').iterdir()
                     if f.name.startswith('utk_')])
    print(f'  Wild dagilim: LFW={lfw_total}  UTK={utk_total}  oran={100*(lfw_total+utk_total)/count_cls("real"):.1f}%')

# ─── AI: StyleGAN2 photorealistic ─────────────────────────────────────────────
ai_need = TARGET - count_cls('ai')
print(f'\n=== AI: +{ai_need} StyleGAN2 fotorealistik gorsel ===')

if ai_need > 0:
    ai_dir = TMP / 'ai_stylegan'
    ai_dir.mkdir(exist_ok=True)
    print('  xhlulu/140k-real-and-fake-faces indiriliyor (~600 MB)...')
    kaggle.api.dataset_download_files('xhlulu/140k-real-and-fake-faces',
                                       path=str(ai_dir), quiet=False)
    zips = list(ai_dir.glob('*.zip'))
    added_ai = 0
    existing_sg = {f.name for f in (TRAIN / 'ai').iterdir()
                   if f.name.startswith('sg2_')}
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            # fake kismi: 'real_vs_fake/real-vs-fake/test/fake/' veya train/fake/
            fake_entries = [e for e in z.namelist()
                            if 'fake' in e.lower()
                            and e.lower().endswith(('.jpg', '.jpeg', '.png'))
                            and not e.endswith('/')]
            print(f'  Zip fake gorsel sayisi: {len(fake_entries)}')
            random.seed(42)
            random.shuffle(fake_entries)
            for e in fake_entries:
                if added_ai >= ai_need:
                    break
                fname = f'sg2_{Path(e).name}'
                if fname in existing_sg or (TRAIN / 'ai' / fname).exists():
                    continue
                dest = TRAIN / 'ai' / fname
                dest.write_bytes(z.read(e))
                existing_sg.add(fname)
                added_ai += 1
                if added_ai % 1000 == 0:
                    print(f'    {added_ai}/{ai_need}')
    print(f'  Eklendi: {added_ai}  |  ai: {count_cls("ai")}')

# ─── DEEPFAKE: kshitizbhargava devami ─────────────────────────────────────────
df_need = TARGET - count_cls('deepfake')
print(f'\n=== DEEPFAKE: +{df_need} gorsel ===')

if df_need > 0:
    df_dir = TMP / 'deepfake'
    df_dir.mkdir(exist_ok=True)
    print('  deepfake-face-images indiriliyor (256 MB)...')
    kaggle.api.dataset_download_files('kshitizbhargava/deepfake-face-images',
                                       path=str(df_dir), quiet=False)
    zips = list(df_dir.glob('*.zip'))
    added_df = 0
    existing_kdf = {f.name for f in (TRAIN / 'deepfake').iterdir()
                    if f.name.startswith('kdf_')}
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            fake_entries = [e for e in z.namelist()
                            if 'Fake' in e
                            and e.lower().endswith(('.jpg', '.jpeg', '.png'))
                            and not e.endswith('/')]
            print(f'  Zip fake gorsel sayisi: {len(fake_entries)}')
            random.seed(99)
            random.shuffle(fake_entries)
            for e in fake_entries:
                if added_df >= df_need:
                    break
                fname = f'kdf_{Path(e).name}'
                if fname in existing_kdf or (TRAIN / 'deepfake' / fname).exists():
                    continue
                dest = TRAIN / 'deepfake' / fname
                dest.write_bytes(z.read(e))
                existing_kdf.add(fname)
                added_df += 1
                if added_df % 500 == 0:
                    print(f'    {added_df}/{df_need}')
    print(f'  Eklendi: {added_df}  |  deepfake: {count_cls("deepfake")}')

# ─── FINAL ────────────────────────────────────────────────────────────────────
print('\n=== FINAL DURUM ===')
report()
print('\nTmp temizleniyor...')
shutil.rmtree(str(TMP), ignore_errors=True)
print('Bitti. Simdi: python fine_tune.py --unfreeze-freq --epochs 15 --lr 1e-4 --batch-size 32')
