import hashlib
from pathlib import Path
from collections import defaultdict

BASE = Path("data/processed")
SPLITS = ["train", "val", "test"]
CLASSES = ["ai", "real", "deepfake"]

for cls in CLASSES:
    all_files = []
    for sp in SPLITS:
        d = BASE / sp / cls
        if d.exists():
            all_files.extend(list(d.glob("*.jpg")))

    print(f"\n{cls.upper()}: {len(all_files)} gorsel taranıyor...")
    hash_map = defaultdict(list)
    for i, f in enumerate(all_files):
        if i % 2000 == 0:
            print(f"  {i}/{len(all_files)}...", flush=True)
        h = hashlib.md5(f.read_bytes()).hexdigest()
        hash_map[h].append(f)

    dups = {h: ps for h, ps in hash_map.items() if len(ps) > 1}
    removed = 0
    for h, paths in dups.items():
        keep = paths[0]
        for f in paths[1:]:
            print(f"  SILINDI: {f.parent.parent.name}/{f.parent.name}/{f.name}")
            f.unlink()
            removed += 1
    print(f"  --> {len(dups)} dup grup, {removed} dosya silindi")

print("\nSONUC:")
for cls in CLASSES:
    for sp in SPLITS:
        d = BASE / sp / cls
        n = len(list(d.glob("*.jpg"))) if d.exists() else 0
        print(f"  {sp}/{cls}: {n}")
