"""
Token gerektirmeyen tum deepfake kaynaklarini tarar, olabildigince cok indirir.
Kullanim: python add_deepfake_max.py
"""
import os, sys, io
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path
from PIL import Image

BASE    = Path("data/processed")
SPLITS  = ["train", "val", "test"]
df_dirs = {s: BASE / s / "deepfake" for s in SPLITS}

print("Mevcut deepfake:")
for s in SPLITS:
    print(f"  {s}: {len(list(df_dirs[s].glob('*.jpg')))}")


def save_images(ds_iter, prefix, split_targets, dirs,
                img_keys=("image","jpg","png","fake_image","manipulated_image"),
                min_size=80, max_scan=1000000):
    saved   = {s: 0 for s in split_targets}
    scanned = 0
    total   = sum(split_targets.values())
    if total == 0:
        print(f"  [{prefix}] Hedef zaten karsilandi.", flush=True)
        return saved

    for sample in ds_iter:
        if all(saved[s] >= split_targets[s] for s in saved):
            break
        if scanned >= max_scan:
            print(f"  [{prefix}] max_scan asildi", flush=True)
            break
        scanned += 1

        raw = None
        for key in img_keys:
            raw = sample.get(key)
            if raw is not None:
                break
        if raw is None:
            continue
        try:
            if isinstance(raw, (bytes, bytearray)):
                img = Image.open(io.BytesIO(raw))
            elif isinstance(raw, Image.Image):
                img = raw
            else:
                continue
        except Exception:
            continue

        if img.mode != "RGB":
            try: img = img.convert("RGB")
            except: continue
        if img.width < min_size or img.height < min_size:
            continue

        split = next((s for s in ("train","val","test") if saved[s] < split_targets[s]), None)
        if split is None:
            break

        out = dirs[split] / f"{prefix}_{saved[split]:05d}.jpg"
        img.save(out, "JPEG", quality=92)
        saved[split] += 1

        done = sum(saved.values())
        if done % 100 == 0 or done == total:
            print(f"  [{prefix}] {done}/{total} "
                  f"(tr={saved['train']} v={saved['val']} te={saved['test']})", flush=True)

    print(f"  [{prefix}] Tamamlandi: {sum(saved.values())}", flush=True)
    return saved


def need(prefix, tr, va, te):
    ex = {s: len(list(df_dirs[s].glob(f"{prefix}_*.jpg"))) for s in SPLITS}
    return {s: max(0, {"train":tr,"val":va,"test":te}[s] - ex[s]) for s in SPLITS}


def load_ds(name, split="train", config=None, trust=False):
    from datasets import load_dataset
    try:
        kw = dict(split=split, streaming=True, trust_remote_code=trust)
        ds = load_dataset(name, config, **kw) if config else load_dataset(name, **kw)
        print(f"  [OK] {name}/{split}", flush=True)
        return ds
    except Exception as e:
        short = str(e)[:120]
        print(f"  [--] {name}/{split}: {short}", flush=True)
        return None


def fake_filter(ds, lkey="label",
                fake_vals={1,"1","fake","FAKE","Fake","deepfake","Deepfake","DEEPFAKE",
                           "manipulated","Manipulated","altered","Altered"}):
    for s in ds:
        v = s.get(lkey)
        if v in fake_vals or str(v).lower() in {str(x).lower() for x in fake_vals}:
            yield s


# ── Kaynak listesi ──────────────────────────────────────────────────────────
# Her tuple: (hf_dataset_name, split, config, label_key_or_None, prefix, tr, va, te)
SOURCES = [
    # Hemg - daha fazla al (onceki 200, simdi 600 hedefle)
    ("Hemg/deepfake-and-real-images",               "train", None,  "label",   "hemg",    600, 120, 120),

    # Bitmind deepfake koleksiyonlari
    ("bitmind/CelebDF-v2-DeepFake",                 "train", None,  None,      "celebdf",  400, 80,  80),
    ("bitmind/FaceForensics",                       "train", None,  None,      "ff_bm",    400, 80,  80),
    ("bitmind/DFDC-DeepFake",                       "train", None,  None,      "dfdc_bm",  300, 60,  60),
    ("bitmind/FaceShifter-DeepFake",                "train", None,  None,      "faceshft", 200, 50,  50),
    ("bitmind/Face2Face-DeepFake",                  "train", None,  None,      "f2f",      200, 50,  50),
    ("bitmind/FaceSwap-DeepFake",                   "train", None,  None,      "fswap_bm", 200, 50,  50),
    ("bitmind/NeuralTextures-DeepFake",             "train", None,  None,      "neuraltex",200, 50,  50),
    ("bitmind/DeepFakes-DeepFake",                  "train", None,  None,      "df_bm",    200, 50,  50),

    # Label-filtered karisik veri setleri
    ("birdy11/deepfake-detection",                  "train", None,  "label",   "birdy",    300, 60,  60),
    ("zanele/deepfakes",                            "train", None,  "label",   "zanele",   200, 50,  50),
    ("OpenForensics/OpenForensics",                 "train", None,  "label",   "openfor",  300, 60,  60),
    ("rahul7star/deepfake-detection-dataset",       "train", None,  "label",   "rahul",    200, 50,  50),
    ("MesutBulent/deepfakes",                       "train", None,  "label",   "mesut",    200, 50,  50),
    ("deepfake-detection/deepfake-detection",       "train", None,  "label",   "dddet",    200, 50,  50),
    ("suchith/deepfake_vs_real",                    "train", None,  "label",   "suchith",  200, 50,  50),
    ("nuwandaa/deepfake-detection-v2",              "train", None,  "label",   "nuwan",    200, 50,  50),
    ("jahnavi/deepfake-detection",                  "train", None,  "label",   "jahnavi",  200, 50,  50),
    ("TempoFunk/dfdc-deepfake-frames",              "train", None,  None,      "tempo",    300, 60,  60),
    ("eliolio/dfdc-deepfake",                       "train", None,  None,      "elio",     300, 60,  60),
    ("Zanele/deepfake",                             "train", None,  "label",   "zanele2",  200, 50,  50),
    ("AINerd/deepfake-detection",                   "train", None,  "label",   "ainerd",   200, 50,  50),
    ("tuananhkl/deepfake-detection",                "train", None,  "label",   "tuananh",  200, 50,  50),
    ("Crazz05/deepfake-images",                     "train", None,  None,      "crazz",    200, 50,  50),
    ("Claxon/deepfakes-dataset",                    "train", None,  None,      "claxon",   200, 50,  50),
    ("NeelNanda5032/deepfake",                      "train", None,  None,      "neel",     200, 50,  50),
    ("Ganesh-Kunwar/deepfake-detection",            "train", None,  "label",   "ganesh",   200, 50,  50),
]

for ds_name, split, config, lkey, prefix, tr, va, te in SOURCES:
    t = need(prefix, tr, va, te)
    if sum(t.values()) == 0:
        print(f"\n[{prefix}] Hedef zaten karsilandi, atlaniyor.", flush=True)
        continue

    print(f"\n[{prefix}] {ds_name} ({split}) -> hedef tr={tr} va={va} te={te}", flush=True)
    ds = load_ds(ds_name, split, config)
    if ds is None:
        continue

    stream = fake_filter(ds, lkey) if lkey else ds
    save_images(stream, prefix, t, df_dirs, max_scan=(tr+va+te)*15)


# ── Ozet ───────────────────────────────────────────────────────────────────
print("\n" + "="*60, flush=True)
print("Tamamlandi! Deepfake dagilimi:", flush=True)
for s in SPLITS:
    n = len(list(df_dirs[s].glob("*.jpg")))
    print(f"  {s}/deepfake: {n}", flush=True)

from collections import Counter
pf = Counter()
for f in df_dirs["train"].glob("*.jpg"):
    pf[f.stem.rsplit("_",1)[0]] += 1
print("\nTrain prefix dagilimi:")
for p, c in sorted(pf.items(), key=lambda x: -x[1]):
    print(f"  {p:25s}: {c}")
print("="*60, flush=True)
