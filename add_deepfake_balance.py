"""
Deepfake sinifini dengele: dagnelies/deepfake-faces kaynagindan ekle.
Hedef: deepfake ~ real/ai ile esit (24800)
"""
import os, zipfile, random, shutil
from pathlib import Path

os.environ['KAGGLE_USERNAME'] = 'mertcanahn'
os.environ['KAGGLE_KEY']      = 'KGAT_4ffa1febccc1375f2e67a5b436b653a2'
import kaggle
kaggle.api.authenticate()

TRAIN  = Path('data/processed/train')
TMP    = Path('_tmp_dfbal')
TMP.mkdir(exist_ok=True)

def count_cls(cls):
    return sum(1 for f in (TRAIN / cls).iterdir()
               if f.suffix.lower() in ('.jpg', '.jpeg', '.png'))

TARGET   = 24800
df_need  = TARGET - count_cls('deepfake')
print(f'Mevcut deepfake: {count_cls("deepfake")}  |  Gerekli: {df_need}')

if df_need <= 0:
    print('Zaten dengeli.')
    exit(0)

df_dir = TMP / 'df'
df_dir.mkdir(exist_ok=True)
existing = {f.name for f in (TRAIN / 'deepfake').iterdir()
            if f.name.startswith('dag_')}

# Once dagnelies dene, basarisiz olursa manjilkarki dene
datasets = [
    ('dagnelies/deepfake-faces', 'dag_', []),  # tum gorseller deepfake
    ('manjilkarki/deepfake-and-real-faces', 'mnj_', ['fake', 'deepfake']),
    ('subhajourney/deepfake-face-images', 'sub_', ['fake', 'deepfake']),
]

added = 0
for dataset_slug, prefix, keywords in datasets:
    if added >= df_need:
        break
    print(f'\n  Deneniyor: {dataset_slug}')
    try:
        kaggle.api.dataset_download_files(dataset_slug,
                                           path=str(df_dir), quiet=False)
    except Exception as e:
        print(f'  HATA: {e}  -> sonraki deneniyor')
        continue

    zips = sorted(df_dir.glob('*.zip'), key=lambda x: x.stat().st_size, reverse=True)
    if not zips:
        continue

    with zipfile.ZipFile(zips[0]) as z:
        all_entries = [e for e in z.namelist()
                       if e.lower().endswith(('.jpg', '.jpeg', '.png'))
                       and not e.endswith('/')]
        if keywords:
            entries = [e for e in all_entries
                       if any(k in e.lower() for k in keywords)]
            if len(entries) < 100:
                entries = all_entries  # keyword eslesme yoksa hepsini kullan
        else:
            entries = all_entries

        print(f'  Zip icinde {len(entries)} gorsel')
        random.seed(55)
        random.shuffle(entries)
        for e in entries:
            if added >= df_need:
                break
            fname = f'{prefix}{Path(e).name}'
            if fname in existing or (TRAIN / 'deepfake' / fname).exists():
                continue
            dest = TRAIN / 'deepfake' / fname
            dest.write_bytes(z.read(e))
            existing.add(fname)
            added += 1
            if added % 1000 == 0:
                print(f'    {added}/{df_need}')

    # Zip'i sil, bir sonraki kaynak icin yer ac
    for z in df_dir.glob('*.zip'):
        z.unlink()

print(f'\nEklendi: {added}  |  deepfake: {count_cls("deepfake")}')
shutil.rmtree(str(TMP), ignore_errors=True)
print('Bitti.')
