"""
Deepfake train -> val/test yeniden dagitim.
Train'den 2180 gorsel val'e, 2180 gorsel test'e tasinir.
Hedef: val ~2500, test ~2500, train ~10200
"""
import random
import shutil
from pathlib import Path

random.seed(42)

TRAIN = Path("data/processed/train/deepfake")
VAL   = Path("data/processed/val/deepfake")
TEST  = Path("data/processed/test/deepfake")

train_files = sorted(TRAIN.glob("*.jpg"))
val_files   = sorted(VAL.glob("*.jpg"))
test_files  = sorted(TEST.glob("*.jpg"))

print(f"Mevcut: train={len(train_files)}  val={len(val_files)}  test={len(test_files)}")

val_need  = 2500 - len(val_files)
test_need = 2500 - len(test_files)

if val_need <= 0 and test_need <= 0:
    print("Val ve test zaten hedefte, islem gerekmez.")
    exit()

# Train'den rastgele sec (reproducible)
to_move = random.sample(train_files, val_need + test_need)
to_val  = to_move[:val_need]
to_test = to_move[val_need:]

print(f"Tasinacak: val={len(to_val)}  test={len(to_test)}")

for f in to_val:
    shutil.move(str(f), str(VAL / f.name))

for f in to_test:
    shutil.move(str(f), str(TEST / f.name))

train_after = len(list(TRAIN.glob("*.jpg")))
val_after   = len(list(VAL.glob("*.jpg")))
test_after  = len(list(TEST.glob("*.jpg")))

print(f"\nSonuc: train={train_after}  val={val_after}  test={test_after}  toplam={train_after+val_after+test_after}")
