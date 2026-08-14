"""
build_manifest.py
=================
data/processed altindaki tum gorselleri tarar ve
data/manifest.csv dosyasini olusturur.

Sutunlar:
  path     — data/processed'e gore goreli yol (ornek: train/ai/ideogram3_00001.jpg)
  cls      — sinif adi: real | ai | deepfake
  split    — train | val | test
  prefix   — dosya adi parse: ideogram3_00001 -> ideogram3
  family   — lfw_* -> lfw, utk_* -> utk, aidet_* -> aidet, diger -> prefix ile ayni
  label    — sayisal etiket: real=0, ai=1, deepfake=2
"""
import re
import csv
from pathlib import Path

BASE   = Path("data/processed")
OUT    = Path("data/manifest.csv")
EXTS   = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL  = {"real": 0, "ai": 1, "deepfake": 2}

def get_prefix(stem: str) -> str:
    m = re.match(r"^(.+)_(\d+)$", stem)
    return m.group(1) if m else stem

def get_family(prefix: str) -> str:
    if prefix.startswith("lfw_"):      return "lfw"
    if prefix.startswith("utk_"):      return "utk"
    if prefix.startswith("aidet_"):    return "aidet"
    if prefix.startswith("sg2_"):      return "sg2"
    if prefix.startswith("kdf_fake_"): return "kdf_fake"
    if prefix.startswith("kdf_"):      return "kdf"       # kdf_HASHID singles
    return prefix

rows = []
for split in ("train", "val", "test"):
    for cls in ("real", "ai", "deepfake"):
        d = BASE / split / cls
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() not in EXTS:
                continue
            prefix = get_prefix(f.stem)
            rows.append({
                "path":   f"{split}/{cls}/{f.name}",
                "cls":    cls,
                "split":  split,
                "prefix": prefix,
                "family": get_family(prefix),
                "label":  LABEL[cls],
            })

# ── Pass 2: remap singletons → misc_{cls} ───────────────────────────────────
# Threshold based on TRAIN count only — sampler only sees training samples.
# A family with <10 train examples produces meaningless per-source weights.
family_train_count: dict = {}
for r in rows:
    if r["split"] == "train":
        key = (r["cls"], r["family"])
        family_train_count[key] = family_train_count.get(key, 0) + 1

remapped = 0
for r in rows:
    key = (r["cls"], r["family"])
    if family_train_count.get(key, 0) < 10:
        r["family"] = f"misc_{r['cls']}"
        remapped += 1

print(f"Pass 2: {remapped} ornek misc_{{cls}} olarak grupland.")

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=["path","cls","split","prefix","family","label"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Manifest yazildi: {OUT}")
print(f"Toplam satir (gorsel): {len(rows)}")

# --- Ozet rapor ---
from collections import defaultdict, Counter

by_split_cls: dict = defaultdict(int)
by_cls_family: dict = defaultdict(Counter)

for r in rows:
    by_split_cls[(r["split"], r["cls"])] += 1
    by_cls_family[r["cls"]][r["family"]] += 1

print()
print("=== Split x Class ===")
for split in ("train","val","test"):
    parts = [f"{cls}={by_split_cls[(split,cls)]}" for cls in ("real","ai","deepfake")]
    print(f"  {split:<6}: {' | '.join(parts)}")

print()
print("=== Buyuk prefixler (train, top-10 per class) ===")
for cls in ("real","ai","deepfake"):
    train_rows = [r for r in rows if r["split"]=="train" and r["cls"]==cls]
    fam_counts: Counter = Counter(r["family"] for r in train_rows)
    top = fam_counts.most_common(10)
    print(f"  {cls}:")
    for fam, cnt in top:
        flag = " *** NO TEST" if not any(
            r["cls"]==cls and r["split"]=="test" and r["family"]==fam for r in rows
        ) else ""
        print(f"    {fam:<30} {cnt:>5}{flag}")

print()
print("=== Test coverage (train-only families) ===")
for cls in ("real","ai","deepfake"):
    train_fams = {r["family"] for r in rows if r["split"]=="train" and r["cls"]==cls}
    test_fams  = {r["family"] for r in rows if r["split"]=="test"  and r["cls"]==cls}
    no_test    = sorted(train_fams - test_fams)
    no_test_counts = [(f, by_cls_family[cls][f]) for f in no_test]
    no_test_counts.sort(key=lambda x: -x[1])
    print(f"  {cls}: {len(no_test)} families with NO test coverage")
    for fam, cnt in no_test_counts[:8]:
        print(f"    {fam:<30} train={cnt}")
    if len(no_test) > 8:
        print(f"    ... ve {len(no_test)-8} kucuk family daha")
