"""
precompute_crops.py
===================
Eğitim gorsellerinde yuz tespiti yapip sonuclari JSON cache'e kaydeder.
Bir kere calistir (~20 dk), sonra FaceAwareCrop her epoch'ta aninda okur.

Kullanim:
    python precompute_crops.py --dry-run      # 200 gorsel ile test
    python precompute_crops.py                # tum egitim seti (~68k gorsel)
    python precompute_crops.py --split val    # val seti de dahil et
"""
import argparse, json, sys, cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

MANIFEST   = Path("data/manifest.csv")
DATA_ROOT  = Path("data/processed")
CACHE_OUT  = Path("data/face_box_cache.json")
TFLITE     = Path("outputs/face_detector.tflite")
HAAR_XML   = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

def build_detector():
    """MediaPipe Tasks API detector (mp.solutions unavailable in 0.10.x)."""
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    base = mp_python.BaseOptions(model_asset_path=str(TFLITE))
    opts = mp_vision.FaceDetectorOptions(
        base_options=base, min_detection_confidence=0.4
    )
    return mp_vision.FaceDetector.create_from_options(opts)

def detect_box(img_bgr, mp_det, haar, max_side: int = 640):
    """Returns [x, y, w, h] in ORIGINAL pixel coords or None.

    Resizes large images to max_side before detection for speed, then
    scales the box back to original coordinates.
    """
    import mediapipe as mp
    h_orig, w_orig = img_bgr.shape[:2]

    # Resize for faster detection (e.g. 2000px → 640px = 10× fewer pixels)
    scale = min(1.0, max_side / max(h_orig, w_orig, 1))
    if scale < 1.0:
        new_w, new_h = int(w_orig * scale), int(h_orig * scale)
        img_detect = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        img_detect = img_bgr
        scale = 1.0

    img_rgb = cv2.cvtColor(img_detect, cv2.COLOR_BGR2RGB)
    box = None

    # MediaPipe
    if mp_det is not None:
        try:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            res = mp_det.detect(mp_img)
            if res.detections:
                best = max(res.detections, key=lambda d: d.categories[0].score)
                bb = best.bounding_box
                box = [bb.origin_x, bb.origin_y, bb.width, bb.height]
        except Exception:
            pass

    # Haar fallback
    if box is None:
        gray  = cv2.cvtColor(img_detect, cv2.COLOR_BGR2GRAY)
        faces = haar.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=3,
            minSize=(int(20 * scale), int(20 * scale)),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            box = [int(x), int(y), int(fw), int(fh)]

    if box is None:
        return None

    # Scale back to original image coordinates
    if scale < 1.0:
        box = [int(v / scale) for v in box]
    return box


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="200 gorsel ile test — cache yazmaz")
    parser.add_argument("--split", default="train",
                        choices=["train", "val", "both"],
                        help="Hangi split islenir (default: train)")
    args = parser.parse_args()

    import csv
    rows = []
    target_splits = {"train", "val"} if args.split == "both" else {args.split}
    with open(MANIFEST, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] in target_splits:
                rows.append(row["path"])

    if args.dry_run:
        import random; random.seed(0)
        rows = random.sample(rows, min(200, len(rows)))
        print(f"DRY-RUN: {len(rows)} gorsel ile test")
    else:
        print(f"Toplam: {len(rows)} gorsel isleniyor ({args.split})")

    # Load existing cache to allow incremental updates
    existing: dict = {}
    if CACHE_OUT.exists() and not args.dry_run:
        with open(CACHE_OUT, encoding="utf-8") as f:
            existing = json.load(f)
        already = sum(1 for p in rows if p in existing)
        print(f"Cache'de zaten var: {already}/{len(rows)} — atlanacak")
        rows = [p for p in rows if p not in existing]
        print(f"Islenenecek: {len(rows)}")

    if not rows:
        print("Hepsi cache'de, islem yok.")
        return

    # Init detectors
    mp_det = None
    if TFLITE.exists():
        try:
            mp_det = build_detector()
            print("MediaPipe Tasks API hazir.")
        except Exception as e:
            print(f"MediaPipe baslatma hatasi: {e} — sadece Haar kullanilacak")
    else:
        print(f"UYARI: {TFLITE} bulunamadi — sadece Haar cascade kullanilacak")

    haar = cv2.CascadeClassifier(HAAR_XML)

    cache = dict(existing)
    found = 0
    errors = 0

    for rel_path in tqdm(rows, ncols=80):
        abs_path = DATA_ROOT / rel_path
        img = cv2.imread(str(abs_path))
        if img is None:
            cache[rel_path] = None
            errors += 1
            continue
        box = detect_box(img, mp_det, haar)
        cache[rel_path] = box
        if box is not None:
            found += 1

    total = len(rows)
    print(f"\nSonuc: {found}/{total} yuz bulundu (%{100*found/max(total,1):.1f})")
    print(f"Hata / okunamayan: {errors}")

    if not args.dry_run:
        CACHE_OUT.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_OUT, "w", encoding="utf-8") as f:
            json.dump(cache, f)
        print(f"Cache kaydedildi: {CACHE_OUT}  ({len(cache)} kayit)")
    else:
        print("DRY-RUN: cache yazilmadi.")


if __name__ == "__main__":
    main()
