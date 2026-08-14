"""
OOD (Out-of-Distribution) coklu kaynak veri toplama.

Her sinifa BIRDEN FAZLA farkli HuggingFace kaynagindan veri eklenir.
Siniflari dengeli tutar; wild_test seti egitimde hic kullanilmaz.

Gercek kaynaklar  : food101, oxford_flowers102, beans, cats_vs_dogs (yuz yok)
AI kaynaklar      : DiffusionDB (cesitli), Midjourney-prompt-dataset, sd-prompts
Deepfake kaynaklar: Wvolf/deepfake-vs-real, dsgiitr/deepfake_and_real_images

Cikti:
  data/processed/train/{real,ai,deepfake}/  <- fine-tune icin ek veri
  data/wild_test/{real,ai,deepfake}/        <- OOD eval, EGITIMDE YOK

Kullanim:
    python collect_diverse_data.py
    python collect_diverse_data.py --per-class 2000 --wild-per-class 500
    python collect_diverse_data.py --dry-run      # indirmeden ozet goster
"""
import os, sys, argparse, random, json, traceback
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from pathlib import Path
from PIL import Image

ROOT = Path(__file__).parent

# Yuz iceren promptlari filtrele (AI icin)
FACE_WORDS = {
    'face', 'portrait', 'person', 'woman', 'man', 'girl', 'boy', 'human',
    'female', 'male', 'selfie', 'headshot', 'people', 'lady', 'gentleman',
    'facial', 'head shot', 'close-up of a', 'anime girl', 'anime boy',
    'beautiful girl', 'beautiful woman',
}

def has_face_prompt(prompt: str) -> bool:
    p = (prompt or '').lower()
    return any(w in p for w in FACE_WORDS)


def save_jpg(img: Image.Image, path: Path, quality: int = 88):
    img.convert('RGB').save(str(path), 'JPEG', quality=quality)


def next_index(directory: Path, prefix: str) -> int:
    """Mevcut en yuksek indeks + 1 dondur (cakismayi onle)."""
    indices = []
    for p in directory.glob(f'{prefix}*.jpg'):
        parts = p.stem.replace(prefix, '')
        if parts.isdigit():
            indices.append(int(parts))
    return (max(indices) + 1) if indices else 0


# ─────────────────────────────────────────────────────────────
#  GERCEK GORUNTU KAYNAKLARI
# ─────────────────────────────────────────────────────────────

def load_food101(n: int, rng: random.Random) -> list:
    """food101 validation — 101 yiyecek kategorisi, yuz yok."""
    from datasets import load_dataset
    ds   = load_dataset('food101', split='validation', streaming=True)
    imgs = []
    for item in ds:
        if len(imgs) >= n + 50: break
        img = item.get('image')
        if img: imgs.append(img)
    rng.shuffle(imgs)
    return imgs[:n]


def load_oxford_flowers(n: int, rng: random.Random) -> list:
    """oxford_flowers102 — 102 cicek turu, tamamen dogal fotograflar."""
    from datasets import load_dataset
    ds   = load_dataset('nelorth/oxford-flowers', split='test', streaming=True)
    imgs = []
    for item in ds:
        if len(imgs) >= n + 50: break
        img = item.get('image')
        if img: imgs.append(img)
    rng.shuffle(imgs)
    return imgs[:n]


def load_beans(n: int, rng: random.Random) -> list:
    """beans — fasulye yaprak hastaligi verisi, tarla fotograflari."""
    from datasets import load_dataset
    ds   = load_dataset('beans', split='test', streaming=True)
    imgs = []
    for item in ds:
        if len(imgs) >= n + 50: break
        img = item.get('image')
        if img: imgs.append(img)
    rng.shuffle(imgs)
    return imgs[:n]


def load_cats_dogs(n: int, rng: random.Random) -> list:
    """cats_vs_dogs — kedi/kopek fotograflari, hayvan cesitliligi."""
    from datasets import load_dataset
    ds   = load_dataset('cats_vs_dogs', split='train', streaming=True)
    imgs = []
    for item in ds:
        if len(imgs) >= n + 50: break
        img = item.get('image')
        if img: imgs.append(img)
    rng.shuffle(imgs)
    return imgs[:n]


# ─────────────────────────────────────────────────────────────
#  AI GORUNTU KAYNAKLARI
# ─────────────────────────────────────────────────────────────

def load_diffusiondb(n: int, rng: random.Random) -> list:
    """DiffusionDB — yuz olmayan promptlar filtrelenerek."""
    from datasets import load_dataset
    for subset in ('large_first_1k', 'large_first_10k', '2m_first_1k'):
        try:
            ds = load_dataset('poloclub/diffusiondb', subset,
                              split='train', streaming=True)
            imgs, rejected = [], 0
            for item in ds:
                if len(imgs) >= n + 100: break
                prompt = item.get('prompt') or ''
                img    = item.get('image')
                if img is None: continue
                if has_face_prompt(prompt):
                    rejected += 1
                    continue
                imgs.append(img)
            print(f"    DiffusionDB ({subset}): {len(imgs)} kabul, {rejected} reddedildi")
            rng.shuffle(imgs)
            return imgs[:n]
        except Exception:
            continue
    return []


def load_midjourney_prompts(n: int, rng: random.Random) -> list:
    """
    Midjourney-style: svjack/MJ-V5-Filtered-Resized-dataset
    Alternatif: philschmid/stable-diffusion-v1-4-inference
    """
    from datasets import load_dataset
    for ds_name, split in [
        ('svjack/MJ-V5-Filtered-Resized-dataset', 'train'),
        ('philschmid/stable-diffusion-v1-4-inference', 'train'),
        ('Gustavosta/Stable-Diffusion-Prompts-generated-images', 'train'),
    ]:
        try:
            ds   = load_dataset(ds_name, split=split, streaming=True)
            imgs = []
            for item in ds:
                if len(imgs) >= n + 50: break
                # Her dataset farkli alan adi kullanabilir
                img = item.get('image') or item.get('img') or item.get('pixel_values')
                if img is None: continue
                if not isinstance(img, Image.Image):
                    continue
                prompt = item.get('prompt') or item.get('text') or ''
                if has_face_prompt(prompt): continue
                imgs.append(img)
            if imgs:
                print(f"    Midjourney-alt ({ds_name}): {len(imgs)} gorsel")
                rng.shuffle(imgs)
                return imgs[:n]
        except Exception:
            continue
    return []


def load_stable_diffusion_diverse(n: int, rng: random.Random) -> list:
    """nateraw/stable-diffusion-images — cesitli SD goruntuler."""
    from datasets import load_dataset
    for ds_name in [
        'nateraw/stable-diffusion-images',
        'lambdalabs/pokemon-blip-captions',
        'huggan/flowers-102-categories',
    ]:
        try:
            ds   = load_dataset(ds_name, split='train', streaming=True)
            imgs = []
            for item in ds:
                if len(imgs) >= n + 50: break
                img    = item.get('image') or item.get('img')
                prompt = item.get('text') or item.get('prompt') or ''
                if img is None or not isinstance(img, Image.Image): continue
                if has_face_prompt(prompt): continue
                imgs.append(img)
            if imgs:
                print(f"    SD-diverse ({ds_name}): {len(imgs)} gorsel")
                rng.shuffle(imgs)
                return imgs[:n]
        except Exception:
            continue
    return []


# ─────────────────────────────────────────────────────────────
#  DEEPFAKE GORUNTU KAYNAKLARI
# ─────────────────────────────────────────────────────────────

def load_deepfake_wvolf(n: int, rng: random.Random) -> list:
    """Wvolf/deepfake-vs-real — farkli deepfake teknikleri."""
    from datasets import load_dataset
    for ds_name, split, label_key, label_val in [
        ('Wvolf/deepfake-vs-real', 'train', 'label', 1),
        ('dsgiitr/deepfake_and_real_images', 'train', 'label', 'fake'),
        ('haywoodsloan/ai-images-dataset', 'train', None, None),
    ]:
        try:
            ds   = load_dataset(ds_name, split=split, streaming=True)
            imgs = []
            for item in ds:
                if len(imgs) >= n + 100: break
                img = item.get('image') or item.get('img')
                if img is None or not isinstance(img, Image.Image): continue
                if label_key and item.get(label_key) != label_val: continue
                imgs.append(img)
            if imgs:
                print(f"    Deepfake ({ds_name}): {len(imgs)} gorsel")
                rng.shuffle(imgs)
                return imgs[:n]
        except Exception:
            continue
    print("    UYARI: Deepfake kaynagi bulunamadi — mevcut deepfake seti korunuyor")
    return []


# ─────────────────────────────────────────────────────────────
#  KAYDETME
# ─────────────────────────────────────────────────────────────

def save_batch(images: list, directory: Path, prefix: str, label: str) -> int:
    if not images:
        return 0
    directory.mkdir(parents=True, exist_ok=True)
    idx   = next_index(directory, prefix)
    saved = 0
    for i, img in enumerate(images):
        try:
            save_jpg(img, directory / f'{prefix}{idx+i:05d}.jpg')
            saved += 1
        except Exception as e:
            print(f"    Kayit hatasi {prefix}{idx+i}: {e}")
    print(f"  [{label}] {directory} <- +{saved} gorsel")
    return saved


def try_source(name: str, loader_fn, n: int, rng: random.Random) -> list:
    """Kaynak yuklemeyi dene; hata olursa bos liste dondur."""
    print(f"  Kaynak deneniyor: {name} (hedef: {n})")
    try:
        imgs = loader_fn(n, rng)
        print(f"    OK: {len(imgs)} gorsel")
        return imgs
    except Exception as e:
        print(f"    ATLA: {e}")
        return []


# ─────────────────────────────────────────────────────────────
#  ANA FONKSIYON
# ─────────────────────────────────────────────────────────────

def current_train_counts() -> dict:
    base = ROOT / 'data/processed/train'
    return {
        cls: len(list((base / cls).glob('*.jpg')))
        for cls in ('real', 'ai', 'deepfake')
        if (base / cls).exists()
    }


def collect(per_class: int, wild_per_class: int, seed: int, dry_run: bool,
            balance: bool = False):
    rng = random.Random(seed)

    # Denge modunda: en kalabalik sinifa esitleyecek kadar ekle
    real_train_n = ai_train_n = df_train_n = per_class
    if balance:
        counts  = current_train_counts()
        target  = max(counts.values()) + per_class   # en buyuge de per_class ekle
        real_train_n = max(0, target - counts.get('real',     0))
        ai_train_n   = max(0, target - counts.get('ai',       0))
        df_train_n   = max(0, target - counts.get('deepfake', 0))
        print(f"\nDenge modu: hedef={target:,}")
        print(f"  Eklenecek — real: {real_train_n}  ai: {ai_train_n}  deepfake: {df_train_n}")

    # --- GERCEK -----------------------------------------------------------
    real_total = real_train_n + wild_per_class
    print("\n=== GERCEK GORUNTU KAYNAKLARI ===")
    real_imgs: list = []
    portion = max(real_total // 4 + 1, 1)

    for name, fn in [
        ('food101',        load_food101),
        ('oxford_flowers', load_oxford_flowers),
        ('beans',          load_beans),
        ('cats_vs_dogs',   load_cats_dogs),
    ]:
        if len(real_imgs) >= real_total:
            break
        need = min(portion, real_total - len(real_imgs))
        real_imgs += try_source(name, fn, need, rng)

    rng.shuffle(real_imgs)
    real_train = real_imgs[:real_train_n]
    real_wild  = real_imgs[real_train_n:real_train_n + wild_per_class]

    # --- AI ---------------------------------------------------------------
    ai_total = ai_train_n + wild_per_class
    print("\n=== AI GORUNTU KAYNAKLARI ===")
    ai_imgs: list = []
    portion = max(ai_total // 3 + 1, 1)

    for name, fn in [
        ('DiffusionDB',    load_diffusiondb),
        ('Midjourney-alt', load_midjourney_prompts),
        ('SD-diverse',     load_stable_diffusion_diverse),
    ]:
        if len(ai_imgs) >= ai_total:
            break
        need = min(portion, ai_total - len(ai_imgs))
        ai_imgs += try_source(name, fn, need, rng)

    rng.shuffle(ai_imgs)
    ai_train = ai_imgs[:ai_train_n]
    ai_wild  = ai_imgs[ai_train_n:ai_train_n + wild_per_class]

    # --- DEEPFAKE ---------------------------------------------------------
    df_total = df_train_n + wild_per_class
    print("\n=== DEEPFAKE GORUNTU KAYNAKLARI ===")
    df_imgs  = try_source('Deepfake-sources', load_deepfake_wvolf, df_total, rng)
    rng.shuffle(df_imgs)
    df_train = df_imgs[:df_train_n]
    df_wild  = df_imgs[df_train_n:df_train_n + wild_per_class]

    # --- KAYDET -----------------------------------------------------------
    if dry_run:
        print("\n--- DRY RUN (kaydetme yok) ---")
        print(f"  Gercek  — train: {len(real_train)}, wild: {len(real_wild)}")
        print(f"  AI      — train: {len(ai_train)},   wild: {len(ai_wild)}")
        print(f"  Deepfake— train: {len(df_train)},   wild: {len(df_wild)}")
        return

    print("\n=== KAYDEDILIYOR ===")
    train_base = ROOT / 'data/processed/train'
    wild_base  = ROOT / 'data/wild_test'

    save_batch(real_train, train_base / 'real',     'food_flower_',  'Gercek train')
    save_batch(real_wild,  wild_base  / 'real',     'wild_real_',    'Gercek wild')
    save_batch(ai_train,   train_base / 'ai',       'diffdb_mj_',    'AI train')
    save_batch(ai_wild,    wild_base  / 'ai',       'wild_ai_',      'AI wild')
    save_batch(df_train,   train_base / 'deepfake', 'df_wvolf_',     'Deepfake train')
    save_batch(df_wild,    wild_base  / 'deepfake', 'wild_df_',      'Deepfake wild')


def report_balance():
    print("\n=== VERI SETI DENGELEME OZETI ===")
    base = ROOT / 'data/processed'
    wild = ROOT / 'data/wild_test'

    rows = {}
    for split in ('train', 'val', 'test'):
        for cls in ('real', 'ai', 'deepfake'):
            d = base / split / cls
            rows.setdefault(split, {})[cls] = len(list(d.glob('*.jpg'))) if d.exists() else 0

    print(f"  {'Split':8s} {'Real':>8s} {'AI':>8s} {'Deepfake':>10s}")
    print(f"  {'-'*38}")
    for split, counts in rows.items():
        r, a, d = counts.get('real',0), counts.get('ai',0), counts.get('deepfake',0)
        flag = ' <-- DENGESIZ' if max(r,a,d) - min(r,a,d) > 500 else ''
        print(f"  {split:8s} {r:>8,} {a:>8,} {d:>10,}{flag}")

    print()
    w = {}
    for cls in ('real', 'ai', 'deepfake'):
        d = wild / cls
        w[cls] = len(list(d.glob('*.jpg'))) if d.exists() else 0
    print(f"  Wild test: real={w['real']:,}  ai={w['ai']:,}  deepfake={w['deepfake']:,}")

    # Denge uyarisi
    train = rows.get('train', {})
    counts = [train.get(c, 0) for c in ('real', 'ai', 'deepfake')]
    if counts and max(counts) - min(counts) > 500:
        print("\n  UYARI: Egitim setinde sinif imbalance > 500 gorsel.")
        print("  fine_tune.py bunu class_weight ile otomatik dengeleyecek.")


def main():
    parser = argparse.ArgumentParser(description='Cesitli OOD veri topla')
    parser.add_argument('--per-class',      type=int, default=1500,
                        help='Her sinif icin egitim adedi (default: 1500)')
    parser.add_argument('--wild-per-class', type=int, default=400,
                        help='Her sinif icin wild_test adedi (default: 400)')
    parser.add_argument('--seed',           type=int, default=42)
    parser.add_argument('--dry-run', action='store_true',
                        help='Indirmeden kac gorsel alacagini goster')
    parser.add_argument('--balance', action='store_true',
                        help='Mevcut dengesizligi de telafi ederek tam esitlik sagla')
    args = parser.parse_args()

    if args.balance:
        counts = current_train_counts()
        print(f"Mevcut: {counts}")
        print(f"--balance: real'e {max(counts.values()) - counts.get('real',0)} ekstra ekleniyor\n")

    print(f"Baz eklenecek: {args.per_class} egitim + {args.wild_per_class} wild_test / sinif")

    collect(args.per_class, args.wild_per_class, args.seed, args.dry_run, args.balance)
    report_balance()

    if not args.dry_run:
        print("\nTamamlandi!")
        print("Sonraki: python fine_tune.py")


if __name__ == '__main__':
    main()
