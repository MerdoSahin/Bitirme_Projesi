"""
Gercek dunya (OOD) degerlendirmesi — donust yok.

Iki set karsilastirir:
  (A) In-distribution : data/processed/test/  <- egitim dagilimiyla ayni kaynak
  (B) Wild / OOD      : data/wild_test/        <- hic gorulmemis farkli kaynaklar

Bu karsilastirma modelin GERCEK performansini gosterir.

Kullanim:
    python eval_wild.py                        # her iki set
    python eval_wild.py --wild-only            # sadece wild test
    python eval_wild.py --model finetuned      # fine-tune sonrasi model
    python eval_wild.py --model finetuned --wild-only
    python eval_wild.py --add-images klasor/  # kendi gorsellerin (etiketsiz)
"""
import os, sys, json, time, argparse
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from PIL import Image
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.model   import DualBranchDetector
from src.dataset import get_spatial_transforms, FFTTransform
from src.utils   import get_device

CHECKPOINTS = {
    'original':  ROOT / 'outputs/checkpoints/best_model.pth',
    'finetuned': ROOT / 'outputs/checkpoints/best_model_finetuned.pth',
}
CLASS_NAMES  = ['real', 'ai', 'deepfake']
BATCH_SIZE   = 32


# ──────────────────────────────────────────────────────────────
#  Dataset: klasordeki tum gorseller
# ──────────────────────────────────────────────────────────────

class FolderDataset(Dataset):
    """
    Beklenen yapi:
        root/
          real/      *.jpg
          ai/        *.jpg
          deepfake/  *.jpg

    Etiketsiz mod (--add-images): sadece root/*.jpg tarar.
    """
    def __init__(self, root: Path, labeled: bool = True):
        self.samples: list[tuple[Path, int]] = []
        self.val_transform = get_spatial_transforms('val')
        self.fft_transform = FFTTransform(224)
        self.labeled = labeled

        if labeled:
            for cls_idx, cls_name in enumerate(CLASS_NAMES):
                cls_dir = root / cls_name
                if not cls_dir.exists():
                    continue
                for ext in ('*.jpg', '*.jpeg', '*.png', '*.webp'):
                    for f in cls_dir.glob(ext):
                        self.samples.append((f, cls_idx))
        else:
            for ext in ('*.jpg', '*.jpeg', '*.png', '*.webp'):
                for f in root.glob(ext):
                    self.samples.append((f, -1))

        print(f"  {root.name}: {len(self.samples)} gorsel")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert('RGB')
        except Exception:
            img = Image.new('RGB', (224, 224), (128, 128, 128))

        spatial = self.val_transform(img)
        freq    = self.fft_transform(img)
        return spatial, freq, label, str(path)


def collate_fn(batch):
    spatial = torch.stack([b[0] for b in batch])
    freq    = torch.stack([b[1] for b in batch])
    labels  = torch.tensor([b[2] for b in batch])
    paths   = [b[3] for b in batch]
    return spatial, freq, labels, paths


# ──────────────────────────────────────────────────────────────
#  Model yukle
# ──────────────────────────────────────────────────────────────

def load_model(model_key: str, device: torch.device):
    ckpt_path = CHECKPOINTS[model_key]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint bulunamadi: {ckpt_path}")

    ckpt  = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model = DualBranchDetector(freeze_backbone=False, num_classes=3)
    state = ckpt.get('state_dict', ckpt.get('model_state_dict', ckpt))
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    # Threshold
    thr_ai = thr_df = 0.40
    thr_file = ROOT / 'outputs/thresholds.json'
    if thr_file.exists():
        with open(thr_file) as f:
            thr = json.load(f)
        thr_ai = thr.get('ai_threshold', 0.40)
        thr_df = thr.get('deepfake_threshold', 0.40)
    else:
        thr_ai = float(ckpt.get('ai_threshold', 0.40))
        thr_df = float(ckpt.get('deepfake_threshold', 0.40))

    meta = ckpt.get('metrics', {})
    print(f"  Checkpoint: epoch={ckpt.get('epoch','?')}  stage={ckpt.get('stage','?')}")
    print(f"  Val metrics: {meta}")
    print(f"  Thresholds: AI>={thr_ai:.4f}  DF>={thr_df:.4f}")
    return model, thr_ai, thr_df


# ──────────────────────────────────────────────────────────────
#  Inference
# ──────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(model, loader, device, thr_ai, thr_df):
    y_true, y_pred, y_paths = [], [], []

    for spatial, freq, labels, paths in loader:
        spatial = spatial.to(device, non_blocking=True)
        freq    = freq.to(device,    non_blocking=True)
        logits  = model(spatial, freq)
        probs   = F.softmax(logits, dim=1).cpu().numpy()

        for p in probs:
            if p[2] >= thr_df:
                pred = 2
            elif p[1] >= thr_ai:
                pred = 1
            else:
                pred = 0
            y_pred.append(pred)

        y_true.extend(labels.numpy().tolist())
        y_paths.extend(paths)

    return np.array(y_true), np.array(y_pred), y_paths


# ──────────────────────────────────────────────────────────────
#  Metrik raporu
# ──────────────────────────────────────────────────────────────

def print_report(set_name: str, y_true, y_pred, show_cm: bool = True):
    # Sadece etiketli ornekler
    mask   = y_true >= 0
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) == 0:
        print(f"  {set_name}: etiketli gorsel yok.")
        return {}

    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average='macro', zero_division=0)
    p   = precision_score(y_true, y_pred, average='macro', zero_division=0)
    r   = recall_score(y_true, y_pred, average='macro', zero_division=0)

    print(f"\n{'='*56}")
    print(f"  {set_name}")
    print(f"{'='*56}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  F1 Macro  : {f1*100:.2f}%")
    print(f"  Prec Macro: {p*100:.2f}%")
    print(f"  Rec Macro : {r*100:.2f}%")
    print(f"  Ornek     : {len(y_true)}")

    print("\n  Sinif bazli:")
    for i, name in enumerate(CLASS_NAMES):
        mask_i = y_true == i
        if mask_i.sum() == 0:
            continue
        p_i = precision_score(y_true, y_pred, labels=[i], average='micro', zero_division=0)
        r_i = recall_score(   y_true, y_pred, labels=[i], average='micro', zero_division=0)
        f_i = f1_score(       y_true, y_pred, labels=[i], average='micro', zero_division=0)
        n_i = mask_i.sum()
        print(f"    {name:10s}: P={p_i*100:.1f}%  R={r_i*100:.1f}%  F1={f_i*100:.1f}%  n={n_i}")

    if show_cm:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        print("\n  Karisiklik Matrisi (satir=gercek, sutun=tahmin):")
        header = '           ' + ''.join(f'{n:>10s}' for n in CLASS_NAMES)
        print(f"  {header}")
        for i, row in enumerate(cm):
            row_str = ''.join(f'{v:>10d}' for v in row)
            print(f"  {CLASS_NAMES[i]:10s}{row_str}")

    return {'accuracy': acc, 'f1_macro': f1, 'n': len(y_true)}


def print_comparison(in_dist: dict, wild: dict):
    if not in_dist or not wild:
        return
    print(f"\n{'='*56}")
    print("  GERCEK DUNYA vs. IN-DISTRIBUTION KARSILASTIRMA")
    print(f"{'='*56}")
    acc_drop = (in_dist['accuracy'] - wild['accuracy']) * 100
    f1_drop  = (in_dist['f1_macro'] - wild['f1_macro']) * 100
    print(f"  In-dist  accuracy : {in_dist['accuracy']*100:.2f}%")
    print(f"  Wild/OOD accuracy : {wild['accuracy']*100:.2f}%  (fark: {-acc_drop:+.2f}%)")
    print(f"  In-dist  F1 Macro : {in_dist['f1_macro']*100:.2f}%")
    print(f"  Wild/OOD F1 Macro : {wild['f1_macro']*100:.2f}%  (fark: {-f1_drop:+.2f}%)")
    if acc_drop > 15:
        print(f"\n  YORUM: {acc_drop:.1f}% dusus — dataset overfitting var.")
        print("  fine_tune.py ile iyilestirebilirsin.")
    elif acc_drop > 5:
        print(f"\n  YORUM: {acc_drop:.1f}% hafif dusus — makul dagilim farki.")
    else:
        print(f"\n  YORUM: Fark minimal — model iyi genellesiyor.")


# ──────────────────────────────────────────────────────────────
#  Etiketsiz mod: hangi gorseller yanlis gitti?
# ──────────────────────────────────────────────────────────────

def print_unlabeled(y_pred, paths):
    print(f"\n  Etiketsiz analiz — {len(y_pred)} gorsel:")
    for pred, path in zip(y_pred, paths):
        print(f"    {CLASS_NAMES[pred]:10s}  {Path(path).name}")


# ──────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='OOD / Wild test degerlendirmesi')
    parser.add_argument('--model',      choices=['original', 'finetuned'],
                        default='original', help='Hangi checkpoint kullanilsin')
    parser.add_argument('--wild-only',  action='store_true',
                        help='Sadece wild_test setini degerlendir')
    parser.add_argument('--add-images', type=str, default=None,
                        help='Etiketsiz gorsel klasoru (tahmin sonuclari yazdirilir)')
    parser.add_argument('--save-json',  type=str, default=None,
                        help='Sonuclari JSON dosyasina kaydet')
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")

    print(f"\n[1/3] Model yukleniyor ({args.model})...")
    model, thr_ai, thr_df = load_model(args.model, device)

    results = {}

    # ── In-distribution test ──────────────────────────────────
    if not args.wild_only:
        test_dir = ROOT / 'data/processed/test'
        if test_dir.exists():
            print("\n[2/3] In-distribution test seti...")
            ds = FolderDataset(test_dir, labeled=True)
            if ds:
                loader = DataLoader(ds, batch_size=BATCH_SIZE,
                                    collate_fn=collate_fn, num_workers=2)
                y_true, y_pred, _ = run_inference(model, loader, device, thr_ai, thr_df)
                results['in_distribution'] = print_report(
                    f'IN-DISTRIBUTION TEST  (data/processed/test)', y_true, y_pred
                )

    # ── Wild / OOD test ──────────────────────────────────────
    wild_dir = ROOT / 'data/wild_test'
    if wild_dir.exists():
        print("\n[3/3] Wild / OOD test seti...")
        ds = FolderDataset(wild_dir, labeled=True)
        if ds:
            loader = DataLoader(ds, batch_size=BATCH_SIZE,
                                collate_fn=collate_fn, num_workers=2)
            y_true, y_pred, _ = run_inference(model, loader, device, thr_ai, thr_df)
            results['wild_ood'] = print_report(
                f'WILD / OOD  (data/wild_test)', y_true, y_pred
            )
    else:
        print("\n  data/wild_test/ bulunamadi.")
        print("  Once: python collect_diverse_data.py")

    # ── Karsilastirma ─────────────────────────────────────────
    if 'in_distribution' in results and 'wild_ood' in results:
        print_comparison(results['in_distribution'], results['wild_ood'])

    # ── Etiketsiz klasor ─────────────────────────────────────
    if args.add_images:
        extra_dir = Path(args.add_images)
        if extra_dir.exists():
            print(f"\n[Etiketsiz] {extra_dir} analiz ediliyor...")
            ds = FolderDataset(extra_dir, labeled=False)
            if ds:
                loader = DataLoader(ds, batch_size=BATCH_SIZE,
                                    collate_fn=collate_fn, num_workers=0)
                _, y_pred, paths = run_inference(model, loader, device, thr_ai, thr_df)
                print_unlabeled(y_pred, paths)

    # ── JSON kaydet ───────────────────────────────────────────
    if args.save_json:
        with open(args.save_json, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nSonuclar kaydedildi: {args.save_json}")

    print()


if __name__ == '__main__':
    main()
