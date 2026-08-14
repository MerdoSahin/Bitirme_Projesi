"""
Deepfake klasorundeki duplicate gorselleri tespit et ve kaldir.
MD5 hash kullanir - ayni piksel verisi = duplicate.
"""
import hashlib
from pathlib import Path
from collections import defaultdict

SPLITS = ["train", "val", "test"]
BASE   = Path("data/processed")

def file_hash(path):
    return hashlib.md5(path.read_bytes()).hexdigest()

print("Deepfake duplicate tarama basliyor...\n")

all_files = []
for sp in SPLITS:
    d = BASE / sp / "deepfake"
    if d.exists():
        files = list(d.glob("*.jpg"))
        all_files.extend(files)
        print(f"  {sp}: {len(files)} gorsel")

print(f"\nToplam: {len(all_files)} gorsel taranıyor...")

hash_map = defaultdict(list)
for i, f in enumerate(all_files):
    if i % 1000 == 0:
        print(f"  {i}/{len(all_files)}...")
    h = file_hash(f)
    hash_map[h].append(f)

duplicates = {h: paths for h, paths in hash_map.items() if len(paths) > 1}
print(f"\nDuplicate grup sayisi: {len(duplicates)}")

removed = 0
for h, paths in duplicates.items():
    # Ilk dosyayi tut, gerisini sil
    keep = paths[0]
    for f in paths[1:]:
        print(f"  SILINIYOR: {f.parent.parent.name}/{f.parent.name}/{f.name}  (kopya: {keep.name})")
        f.unlink()
        removed += 1

print(f"\nSilinen: {removed} duplicate gorsel")

# Sonuc
for sp in SPLITS:
    d = BASE / sp / "deepfake"
    if d.exists():
        n = len(list(d.glob("*.jpg")))
        print(f"  {sp}: {n} gorsel kaldi")
