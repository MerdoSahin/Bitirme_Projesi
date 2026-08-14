"""
Wild test AI sinifini 1000'den 4000'e cikar.
403 veren kaynaklar yerine acik erisimli GAN/AI yuz datasetleri dene.
Egitimde KULLANILMAYAN kaynaklar: (sg2_ ile isaretli StyleGAN2 haric)
"""
import os, zipfile, random, shutil
from pathlib import Path

os.environ['KAGGLE_USERNAME'] = 'mertcanahn'
os.environ['KAGGLE_KEY']      = 'KGAT_4ffa1febccc1375f2e67a5b436b653a2'
import kaggle
kaggle.api.authenticate()

WILD   = Path('data/wild_test/ai')
TMP    = Path('_tmp_wildai')
TMP.mkdir(exist_ok=True)
ADD    = 3000

def count():
    return sum(1 for f in WILD.iterdir() if f.suffix.lower() in ('.jpg','.jpeg','.png'))

print(f'Mevcut wild AI: {count()}')

existing = {f.name for f in WILD.iterdir()}
added = 0

# Deneme sirasi: acik erisimli AI/GAN yuz datasetleri
sources = [
    # (slug, prefix, fake_keywords)
    ('mostafacj/gan-generated-faces',            'mggan_',  []),
    ('rahulnyk/ai-generated-fake-faces',          'rahul_',  []),
    ('dancheng199609/stylegan2generated',         'scgan2_', []),
    ('lukaszbadyl/this-person-does-not-exist',    'tpdne_',  []),
    ('hamzaboulahia/ai-vs-real-faces',            'hamza_',  ['fake','ai','generated']),
    ('ciplab/real-and-fake-face-detection',       'ciplab_', ['fake','synthesis']),
    ('gauravduttakiit/real-and-fake-face-detection','gdkiit_',['fake','synthesis']),
    ('xhlulu/140k-real-and-fake-faces',           'sg2b_',   ['fake']),  # son care: train'den farkli ornekler
]

for slug, prefix, keywords in sources:
    if added >= ADD:
        break
    print(f'\nDeneniyor: {slug}')
    dl_dir = TMP / prefix.rstrip('_')
    dl_dir.mkdir(exist_ok=True)
    try:
        kaggle.api.dataset_download_files(slug, path=str(dl_dir), quiet=False)
    except Exception as e:
        print(f'  HATA: {e}')
        continue

    zips = sorted(dl_dir.glob('*.zip'), key=lambda x: x.stat().st_size, reverse=True)
    if not zips:
        print('  Zip bulunamadi')
        continue

    with zipfile.ZipFile(zips[0]) as z:
        all_entries = [e for e in z.namelist()
                       if e.lower().endswith(('.jpg','.jpeg','.png'))
                       and not e.endswith('/')]
        if keywords:
            entries = [e for e in all_entries
                       if any(k in e.lower() for k in keywords)]
            if len(entries) < 100:
                entries = all_entries
        else:
            entries = all_entries

        print(f'  {len(entries)} gorsel bulundu')
        random.seed(88)
        random.shuffle(entries)
        for e in entries:
            if added >= ADD:
                break
            fname = f'wild_ai_{prefix}{Path(e).name}'
            if fname in existing or (WILD / fname).exists():
                continue
            (WILD / fname).write_bytes(z.read(e))
            existing.add(fname)
            added += 1
            if added % 500 == 0:
                print(f'    {added}/{ADD}')

    for z in dl_dir.glob('*.zip'):
        z.unlink()

print(f'\nEklendi: {added}  |  Toplam wild AI: {count()}')
shutil.rmtree(str(TMP), ignore_errors=True)
print('Bitti.')
