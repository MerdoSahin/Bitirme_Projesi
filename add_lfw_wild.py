"""
Mevcut LFW sayisini artir: real sinifina 4000 daha ekle.
Simdi in-the-wild real: 1036 (LFW) + 2000 (UTK) = 3036
Hedef: 1036 + 4000 = 5036 LFW  -> wild_ratio = 7036/15800 = 44.5%
"""
import os, zipfile, random
from pathlib import Path

os.environ['KAGGLE_USERNAME'] = 'mertcanahn'
os.environ['KAGGLE_KEY']      = 'KGAT_4ffa1febccc1375f2e67a5b436b653a2'
import kaggle
kaggle.api.authenticate()

TRAIN   = Path('data/processed/train')
TMP     = Path('_tmp_lfw2')
TMP.mkdir(exist_ok=True)

ADD_COUNT = 4000

def count_cls(cls):
    return sum(1 for f in (TRAIN / cls).iterdir()
               if f.suffix.lower() in ('.jpg', '.jpeg', '.png'))

print(f"Mevcut real: {count_cls('real')}")

# Zaten eklenmis LFW isimlerini bul (tekrar eklememek icin)
existing = {f.name for f in (TRAIN / 'real').iterdir()
            if f.name.startswith('lfw_')}
print(f"Zaten eklenmis LFW: {len(existing)}")

print(f"\nLFW indiriliyor (118 MB)...")
kaggle.api.dataset_download_files('jessicali9530/lfw-dataset',
                                   path=str(TMP), quiet=False)

zips = list(TMP.glob('*.zip'))
if not zips:
    print("HATA: zip bulunamadi!")
    exit(1)

added = 0
with zipfile.ZipFile(zips[0]) as z:
    img_entries = [e for e in z.namelist()
                   if e.lower().endswith(('.jpg', '.jpeg', '.png'))
                   and not e.endswith('/')]
    print(f"Zip icinde {len(img_entries)} gorsel")
    random.seed(99)
    random.shuffle(img_entries)
    for entry in img_entries:
        if added >= ADD_COUNT:
            break
        fname = f'lfw_{Path(entry).name}'
        if fname in existing:
            continue
        dest = TRAIN / 'real' / fname
        if dest.exists():
            existing.add(fname)
            continue
        dest.write_bytes(z.read(entry))
        existing.add(fname)
        added += 1
        if added % 500 == 0:
            print(f"  {added}/{ADD_COUNT}")

print(f"\nEklendi: {added}")
print(f"Yeni real: {count_cls('real')}")
print(f"LFW toplam: {len([f for f in (TRAIN/'real').iterdir() if f.name.startswith('lfw_')])}")

import shutil
shutil.rmtree(str(TMP), ignore_errors=True)
print("Bitti.")
