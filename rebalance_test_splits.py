"""
rebalance_test_splits.py
========================
Train-only prefix'leri tespit edip test/val split'lerine örnek taşır.

Sorunlar:
  AI    : sg2(5383), extra_ai(900), diffdb_mj(434), pixart(250), aidet_*(750+) — test yok
  REAL  : celeba(6000), bmreal(2319), food_flower(1552), lfw_*(~1100), utk_*(~300) — test yok
  DF    : (genel olarak iyi, kontrol edilecek)

Strateji:
  Her class+family için: test < MIN_TEST ise train'den taşı.
  Maksimum taşıma: min(cap_per_family, total * test_ratio)
  lfw_*, utk_*, aidet_* → family olarak grupla (tek tek değil)
"""
import re, random, shutil
from pathlib import Path
from collections import defaultdict

random.seed(42)

BASE        = Path("data/processed")
MIN_TEST    = 50      # her family için minimum test sayısı
TEST_RATIO  = 0.15
VAL_RATIO   = 0.075
CAP_TEST    = 800     # büyük prefixler için maks taşıma (celeba, sg2 gibi)

# ── Prefix family grouping ──────────────────────────────────────────────────

def family_of(prefix: str) -> str:
    if prefix.startswith("lfw_"):    return "lfw"
    if prefix.startswith("utk_"):    return "utk"
    if prefix.startswith("aidet_"):  return "aidet"
    return prefix

def get_prefix(stem: str) -> str:
    m = re.match(r"^(.+?)_(\d+)$", stem)
    return m.group(1) if m else stem

# ── Collect all files by class / family / split ─────────────────────────────

def collect(cls: str):
    """Returns {family: {split: [Path, ...]}}"""
    result = defaultdict(lambda: defaultdict(list))
    for split in ("train", "val", "test"):
        d = BASE / split / cls
        if not d.exists():
            continue
        for f in sorted(d.glob("*.jpg")):
            prefix = get_prefix(f.stem)
            fam    = family_of(prefix)
            result[fam][split].append(f)
    return result

# ── Move files ───────────────────────────────────────────────────────────────

def move_files(files, src_split: str, dst_split: str, cls: str, n: int):
    """Randomly select n files from files list and move src_split → dst_split."""
    to_move = random.sample(files, min(n, len(files)))
    dst_dir = BASE / dst_split / cls
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in to_move:
        dst = dst_dir / f.name
        if not dst.exists():
            shutil.move(str(f), str(dst))
    return len(to_move)

# ── Main ─────────────────────────────────────────────────────────────────────

total_moved = {"test": 0, "val": 0}

for cls in ("ai", "real", "deepfake"):
    fam_data = collect(cls)
    print(f"\n=== {cls.upper()} ===")

    for fam, splits in sorted(fam_data.items(), key=lambda x: -len(x[1].get("train", []))):
        train_files = list(splits.get("train", []))
        val_files   = list(splits.get("val",   []))
        test_files  = list(splits.get("test",  []))

        total_all = len(train_files) + len(val_files) + len(test_files)

        # ── Move to test ──────────────────────────────────────────────────
        need_test = max(0, MIN_TEST - len(test_files))
        if need_test > 0 and len(train_files) > 30:
            target = min(
                need_test,
                int(total_all * TEST_RATIO) - len(test_files),
                CAP_TEST,
                len(train_files) // 3,   # never take >1/3 of train
            )
            if target > 0:
                moved = move_files(train_files, "train", "test", cls, target)
                # Update local list for subsequent val calculation
                train_files = [f for f in train_files if not (BASE / "test" / cls / f.name).exists()]
                total_moved["test"] += moved
                print(f"  {fam:<25}  test+=  {moved:>4}  "
                      f"(was {len(test_files)}, now ~{len(test_files)+moved})")

        # ── Move to val ───────────────────────────────────────────────────
        need_val = max(0, int(MIN_TEST * VAL_RATIO / TEST_RATIO) - len(val_files))
        if need_val > 0 and len(train_files) > 30:
            target = min(
                need_val,
                int(total_all * VAL_RATIO) - len(val_files),
                int(CAP_TEST * VAL_RATIO / TEST_RATIO),
                len(train_files) // 4,
            )
            if target > 0:
                moved = move_files(train_files, "train", "val", cls, target)
                total_moved["val"] += moved
                print(f"  {fam:<25}  val +=  {moved:>4}")

print(f"\n=== TOPLAM TAŞINAN ===")
print(f"  → test: {total_moved['test']}")
print(f"  → val : {total_moved['val']}")

# ── Final count ──────────────────────────────────────────────────────────────
print("\n=== AFTER REBALANCE ===")
for cls in ("ai", "real", "deepfake"):
    counts = {s: sum(1 for _ in (BASE / s / cls).glob("*.jpg"))
              for s in ("train", "val", "test") if (BASE / s / cls).exists()}
    print(f"  {cls:<10} train={counts.get('train',0):>6} "
          f"val={counts.get('val',0):>5} test={counts.get('test',0):>5}")
