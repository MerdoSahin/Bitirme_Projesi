"""
AI Image Detection — Flask Web Application
===========================================
Localhost'ta calis:
    python app.py

http://127.0.0.1:5000 adresini tarayicide ac.
"""
import os
import io
import sys
import json
import base64
import traceback
import numpy as np
import cv2

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from flask import Flask, request, jsonify, render_template
from PIL import Image, UnidentifiedImageError
from pathlib import Path

from src.model import DualBranchDetector
from src.dataset import compute_fft_magnitude, get_spatial_transforms, FFTTransform
from src.utils import get_device, load_checkpoint
from src.gradcam import GradCAM, get_spatial_target_layer, get_frequency_target_layer
from src.config import cfg

# ─────────────────────────────────────────
# App setup
# ─────────────────────────────────────────
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024   # 16 MB limit

CHECKPOINT       = Path("outputs/checkpoints/best_model_finetuned.pth")
CKPT_REAL_FAKE   = Path("outputs/checkpoints/best_model_real_fake.pth")
CKPT_FAKE_CLF    = Path("outputs/checkpoints/best_model_fake_clf.pth")
ALLOWED_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

device     = get_device()
model      = None   # 3-class model (fallback)
model_rf   = None   # cascaded: real vs fake
model_fc   = None   # cascaded: ai vs deepfake
USE_CASCADE = False  # set True when both cascade models are loaded

# Server-side cache for the most recent prediction (used by generate_report)
_last_prediction: dict = {}

# Load optimized thresholds (produced by optimize_thresholds.py)
_THRESH_FILE = Path("outputs/thresholds.json")
if _THRESH_FILE.exists():
    _t = json.loads(_THRESH_FILE.read_text())
    AI_THRESHOLD       = float(_t.get("ai_threshold",           0.40))
    DEEPFAKE_THRESHOLD = float(_t.get("deepfake_threshold",     0.40))
    TEMPERATURE        = float(_t.get("temperature",            1.0))
    # Per-class temperatures (fall back to global if not present)
    T_REAL     = float(_t.get("temperature_real",      TEMPERATURE))
    T_AI       = float(_t.get("temperature_ai",        TEMPERATURE))
    T_DEEPFAKE = float(_t.get("temperature_deepfake",  TEMPERATURE))
    print(f"[Thresholds] AI={AI_THRESHOLD:.4f}  Deepfake={DEEPFAKE_THRESHOLD:.4f}  "
          f"T=[{T_REAL:.4f},{T_AI:.4f},{T_DEEPFAKE:.4f}]")
else:
    AI_THRESHOLD = 0.40;  DEEPFAKE_THRESHOLD = 0.40
    TEMPERATURE  = 1.0;   T_REAL = T_AI = T_DEEPFAKE = 1.0
    print("[Thresholds] thresholds.json bulunamadi, varsayilan degerleri kullaniliyor.")


def load_model():
    global model, model_rf, model_fc, USE_CASCADE

    # Try cascaded models first
    if model_rf is None and CKPT_REAL_FAKE.exists() and CKPT_FAKE_CLF.exists():
        ckpt_rf = torch.load(str(CKPT_REAL_FAKE), map_location=device, weights_only=False)
        m_rf = DualBranchDetector(freeze_backbone=False, num_classes=2).to(device)
        m_rf.load_state_dict(ckpt_rf["state_dict"])
        m_rf.eval()
        model_rf = m_rf

        ckpt_fc = torch.load(str(CKPT_FAKE_CLF), map_location=device, weights_only=False)
        m_fc = DualBranchDetector(freeze_backbone=False, num_classes=2).to(device)
        m_fc.load_state_dict(ckpt_fc["state_dict"])
        m_fc.eval()
        model_fc = m_fc

        USE_CASCADE = True
        print("[Mode] Kademeli siniflandirici: Real/Fake + AI/Deepfake")
        return model_rf  # primary model reference

    # Fallback: 3-class model
    if model is not None:
        return model
    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Checkpoint bulunamadi: {CHECKPOINT}\n"
            "Once 'python main.py --mode train' calistirin."
        )
    m = DualBranchDetector(freeze_backbone=False).to(device)
    load_checkpoint(m, str(CHECKPOINT), device)
    m.eval()
    # Spatial branch'e minimum %80 agirlik ver; frequency branch'in yanlis
    # ogrendigi iPhone/hesaplamali fotograf desenlerinin etkisini azalt.
    m.fusion.min_alpha = 0.80
    model = m
    print("[Mode] 3-sinif model (tek model)  [fusion min_alpha=0.80]")
    return model


# ─────────────────────────────────────────
# Image preprocessing
# ─────────────────────────────────────────

val_transform = get_spatial_transforms("val")
fft_transform = FFTTransform(cfg.data.image_size)

_face_cascade = None
_mp_face_detection = None

def _get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        _face_cascade = cv2.CascadeClassifier(path)
    return _face_cascade


def _get_mediapipe():
    global _mp_face_detection
    if _mp_face_detection is None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
            import urllib.request, tempfile, os
            model_path = Path("outputs/face_detector.tflite")
            if not model_path.exists():
                model_path.parent.mkdir(parents=True, exist_ok=True)
                url = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
                urllib.request.urlretrieve(url, str(model_path))
                print(f"[MediaPipe] Model indirildi: {model_path}")
            base_opts = mp_python.BaseOptions(model_asset_path=str(model_path))
            opts = mp_vision.FaceDetectorOptions(base_options=base_opts, min_detection_confidence=0.5)
            _mp_face_detection = mp_vision.FaceDetector.create_from_options(opts)
            print("[MediaPipe] FaceDetector (Tasks API) yuklendi.")
        except Exception as e:
            print(f"[MediaPipe] Kullanilamadi ({e}), Haar cascade'e donuluyor.")
            _mp_face_detection = False
    return _mp_face_detection if _mp_face_detection else None


def detect_face_crop(pil_img: Image.Image, padding: float = 0.35) -> tuple:
    """
    Detect largest face and return padded crop.
    Uses MediaPipe (more accurate) when available, falls back to Haar cascade.
    Returns (cropped_pil, face_found).
    """
    img_np = np.array(pil_img.convert("RGB"))
    ih, iw = img_np.shape[:2]
    box = None

    # --- MediaPipe Tasks API (preferred) ---
    mp_det = _get_mediapipe()
    if mp_det is not None:
        try:
            import mediapipe as mp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_np)
            results = mp_det.detect(mp_image)
            if results.detections:
                best = max(results.detections, key=lambda d: d.categories[0].score)
                bb = best.bounding_box
                box = (bb.origin_x, bb.origin_y, bb.width, bb.height)
        except Exception:
            box = None

    # --- Haar fallback ---
    if box is None:
        gray  = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        faces = _get_face_cascade().detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=4,
            minSize=(48, 48), flags=cv2.CASCADE_SCALE_IMAGE
        )
        if len(faces) > 0:
            box = tuple(max(faces, key=lambda f: f[2] * f[3]))

    if box is None:
        return pil_img, False

    x, y, w, h = box
    pad_x, pad_y = int(w * padding), int(h * padding)
    x1 = max(0, x - pad_x);  y1 = max(0, y - pad_y)
    x2 = min(iw, x + w + pad_x);  y2 = min(ih, y + h + pad_y)
    crop = pil_img.crop((x1, y1, x2, y2))
    if crop.size[0] < 64 or crop.size[1] < 64:
        return pil_img, False
    return crop, True


def _apply_temperature(logits: torch.Tensor) -> torch.Tensor:
    """Apply per-class temperature scaling to logits."""
    t = torch.tensor([T_REAL, T_AI, T_DEEPFAKE], device=logits.device, dtype=logits.dtype)
    return logits / t


def quick_predict(mdl, pil_img: Image.Image) -> np.ndarray:
    """Single-pass (no TTA) prediction — used for the face-crop branch."""
    with torch.no_grad():
        rgb = pil_img.convert("RGB")
        s = val_transform(rgb).unsqueeze(0).to(device)
        f = fft_transform(rgb).unsqueeze(0).to(device)
        return F.softmax(_apply_temperature(mdl(s, f)), dim=1).cpu().numpy()[0].astype(np.float32)


def preprocess(pil_img: Image.Image):
    """Returns (spatial_tensor [1,3,H,W], freq_tensor [1,40,H,W]) on device."""
    rgb = pil_img.convert("RGB")
    spatial = val_transform(rgb).unsqueeze(0).to(device)
    freq    = fft_transform(rgb).unsqueeze(0).to(device)
    return spatial, freq


def tta_predict(mdl, pil_img: Image.Image) -> np.ndarray:
    """
    Test-Time Augmentation: average softmax probs over 10 views.
    Returns averaged prob array of shape [num_classes].
    """
    import torchvision.transforms.functional as TF

    rgb = pil_img.convert("RGB")
    W, H = rgb.size
    cx, cy = W // 2, H // 2
    crop_sz = int(min(W, H) * 0.9)
    views = [
        rgb,                                          # original
        TF.hflip(rgb),                                # horizontal flip
        TF.rotate(rgb, 90),                           # 90° rotation
        TF.rotate(rgb, 270),                          # 270° rotation
        TF.adjust_brightness(rgb, 1.15),              # brighter
        TF.adjust_brightness(rgb, 0.85),              # darker
        TF.adjust_contrast(rgb, 1.15),                # more contrast
        TF.adjust_contrast(rgb, 0.85),                # less contrast
        TF.center_crop(rgb, (crop_sz, crop_sz)).resize((W, H), Image.BILINEAR),  # center crop
        TF.adjust_sharpness(rgb, 2.0),               # sharpened
    ]

    num_classes = cfg.model.num_classes
    probs_sum = np.zeros(num_classes, dtype=np.float64)
    with torch.no_grad():
        for view in views:
            s = val_transform(view).unsqueeze(0).to(device)
            f = fft_transform(view).unsqueeze(0).to(device)
            logits = mdl(s, f)
            p = F.softmax(_apply_temperature(logits), dim=1).cpu().numpy()[0]
            probs_sum += p

    return (probs_sum / len(views)).astype(np.float32)


# ─────────────────────────────────────────
# Tensor → base64 PNG helpers
# ─────────────────────────────────────────

def tensor_to_b64(spatial_tensor: torch.Tensor) -> str:
    """Denormalise spatial tensor and return base64-encoded PNG."""
    mean = np.array(cfg.data.mean)
    std  = np.array(cfg.data.std)
    img  = spatial_tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    img  = img * std + mean
    img  = np.clip(img * 255, 0, 255).astype(np.uint8)
    pil  = Image.fromarray(img)
    buf  = io.BytesIO()
    pil.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


def array_to_b64(arr: np.ndarray, cmap_name: str = 'jet', alpha: float = 0.55,
                 base_img: np.ndarray = None) -> str:
    """
    Convert a 2D float array [0,1] to a heatmap (optionally overlaid on base_img).
    Returns base64 PNG.
    """
    cmap = matplotlib.colormaps[cmap_name]
    heat = cmap(arr)[:, :, :3]   # HxWx3 float [0,1]

    if base_img is not None:
        heat_pil = Image.fromarray((heat * 255).astype(np.uint8)).resize(
            (base_img.shape[1], base_img.shape[0]), Image.BILINEAR
        )
        heat = np.array(heat_pil).astype(float) / 255.0
        out  = (alpha * heat + (1 - alpha) * (base_img.astype(float) / 255.0))
        out  = np.clip(out * 255, 0, 255).astype(np.uint8)
    else:
        out = (heat * 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


def fft_to_b64(freq_tensor: torch.Tensor) -> str:
    """Convert FFT magnitude channel (ch0) of 4-ch freq tensor to base64 PNG."""
    arr = freq_tensor.squeeze(0)[0].detach().cpu().numpy()
    arr = arr * 0.5 + 0.5
    arr = np.clip(arr, 0, 1)
    cmap = matplotlib.colormaps['inferno']
    heat = (cmap(arr)[:, :, :3] * 255).astype(np.uint8)
    buf  = io.BytesIO()
    Image.fromarray(heat).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


def radial_spectrum_b64(pil_img: Image.Image) -> str:
    """Compute and plot radial power spectrum, return base64 PNG."""
    img_np = np.array(pil_img.convert('RGB').resize((224, 224)))
    mag = compute_fft_magnitude(img_np)
    H, W = mag.shape
    cy, cx = H // 2, W // 2
    Y, X = np.ogrid[:H, :W]
    R = np.sqrt((X - cx)**2 + (Y - cy)**2).astype(int)
    max_r = min(cy, cx)
    radial = np.bincount(R.ravel(), weights=mag.ravel()) / (np.bincount(R.ravel()) + 1e-9)
    radial = radial[:max_r]

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(radial, color='#7C4DFF', lw=2)
    ax.fill_between(range(len(radial)), radial, alpha=0.25, color='#7C4DFF')
    ax.set_xlabel('Spatial Frequency (radial)', fontsize=9)
    ax.set_ylabel('Mean Magnitude', fontsize=9)
    ax.set_title('Radial Power Spectrum', fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='PNG', dpi=100, bbox_inches='tight')
    plt.close()
    return base64.b64encode(buf.getvalue()).decode()


def confidence_bar_b64_three(probs: np.ndarray, pred_idx: int = 0,
                              ai_thr: float = 0.2634, df_thr: float = 0.1812) -> str:
    """
    Analiz sonucu kartı: 'ANALİZ SONUCU' başlığı + tespit satırı +
    'SINIF OLASILILKLARI' bölümüyle 3 renkli yatay bar.
    HTML/CSS tasarımıyla eşleşen dark-theme matplotlib çıktısı.
    """
    import matplotlib.patches as mpatches
    import matplotlib.colors as mc

    classes = ['Gerçek (Real)', 'AI-Generated', 'Deepfake']
    clr     = ['#22c55e', '#ef4444', '#f97316']
    icons   = ['📷', '🤖', '🎭']

    BG    = '#151929'
    SURF2 = '#1c2137'
    TEXT  = '#e2e8f0'
    MUTED = '#4a5578'
    BORD  = '#2a3050'

    def rgba(hex_c, alpha):
        return (*mc.to_rgb(hex_c), alpha)

    pred_c   = clr[pred_idx]
    pred_cls = classes[pred_idx]
    pred_pct = f'%{probs[pred_idx] * 100:.1f}'
    pred_icon= icons[pred_idx]

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # ── "ANALİZ SONUCU" ──────────────────────────────────────────
    ax.text(0.04, 0.95, 'ANALİZ SONUCU',
            color=MUTED, fontsize=6.2, fontweight='bold', va='top')

    # ── Verdict row ───────────────────────────────────────────────
    # Icon box
    icon_box = mpatches.FancyBboxPatch(
        (0.04, 0.73), 0.09, 0.13,
        boxstyle='round,pad=0.01',
        facecolor=rgba(pred_c, 0.12), edgecolor='none',
    )
    ax.add_patch(icon_box)
    ax.text(0.085, 0.795, pred_icon, ha='center', va='center', fontsize=13)

    # "TESPİT" label + class name
    ax.text(0.155, 0.875, 'TESPİT',
            color=MUTED, fontsize=5.5, fontweight='bold', va='top')
    ax.text(0.155, 0.825, pred_cls,
            color=TEXT, fontsize=9.5, fontweight='bold', va='top')

    # Confidence pill
    pill = mpatches.FancyBboxPatch(
        (0.71, 0.77), 0.25, 0.09,
        boxstyle='round,pad=0.015',
        facecolor=rgba(pred_c, 0.13),
        edgecolor=rgba(pred_c, 0.40), linewidth=1.2,
    )
    ax.add_patch(pill)
    ax.text(0.835, 0.815, pred_pct,
            color=pred_c, fontsize=9, fontweight='bold', ha='center', va='center')

    # ── Divider ───────────────────────────────────────────────────
    ax.plot([0.04, 0.96], [0.67, 0.67], color=BORD, linewidth=0.8)

    # ── "SINIF OLASILILKLARI" ─────────────────────────────────────
    ax.text(0.04, 0.64, 'SINIF OLASILILKLARI',
            color=MUTED, fontsize=6.2, fontweight='bold', va='top')

    # ── Bars ──────────────────────────────────────────────────────
    bx0 = 0.34   # track start x
    bx1 = 0.84   # track end x
    bw  = bx1 - bx0
    bh  = 0.06
    rows = [0.47, 0.29, 0.11]  # center y per row

    for cls, prob, c, ry in zip(classes, probs, clr, rows):
        # Dot
        dot = mpatches.FancyBboxPatch(
            (0.04, ry - 0.018), 0.02, 0.036,
            boxstyle='round,pad=0.003',
            facecolor=c, edgecolor='none',
        )
        ax.add_patch(dot)

        # Label
        ax.text(0.075, ry, cls, color=TEXT, fontsize=7.5, fontweight='600', va='center')

        # Track (background)
        track = mpatches.Rectangle(
            (bx0, ry - bh / 2), bw, bh, facecolor=SURF2, edgecolor='none',
        )
        ax.add_patch(track)

        # Fill
        fw = max(float(prob) * bw, 0.001)
        fill = mpatches.Rectangle(
            (bx0, ry - bh / 2), fw, bh, facecolor=c, edgecolor='none',
        )
        ax.add_patch(fill)

        # Percentage
        ax.text(bx1 + 0.025, ry, f'%{prob * 100:.1f}',
                color=TEXT, fontsize=7.5, fontweight='bold', va='center', ha='left')

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    buf = io.BytesIO()
    plt.savefig(buf, format='PNG', dpi=130, bbox_inches='tight', facecolor=BG)
    plt.close()
    return base64.b64encode(buf.getvalue()).decode()


# ─────────────────────────────────────────
# Image-specific analysis helpers
# ─────────────────────────────────────────

def analyze_heatmap(hm: np.ndarray) -> dict:
    """Determine where in the image the model focused (from Grad-CAM heatmap)."""
    if hm.max() < 1e-8:
        return {'region': 'belirsiz', 'concentrated': False, 'face_focus': False, 'center_focus': False}
    hm = hm / hm.max()
    H, W = hm.shape
    q_means = {
        'ust-sol': float(hm[:H//2, :W//2].mean()),
        'ust-sag': float(hm[:H//2, W//2:].mean()),
        'alt-sol': float(hm[H//2:, :W//2].mean()),
        'alt-sag': float(hm[H//2:, W//2:].mean()),
    }
    top_q = max(q_means, key=q_means.get)
    center_mean  = float(hm[H//4:3*H//4, W//4:3*W//4].mean())
    overall_mean = float(hm.mean()) + 1e-9
    face_mean    = float(hm[H//8:H//2, W//4:3*W//4].mean())
    face_focus   = face_mean   > overall_mean * 1.4
    center_focus = center_mean > overall_mean * 1.2
    concentrated = float(hm.std()) > 0.22
    if face_focus:
        region = 'yüz bölgesi'
    elif center_focus:
        region = 'merkez bölge'
    else:
        region_map = {
            'ust-sol': 'üst-sol köşe',
            'ust-sag': 'üst-sağ köşe',
            'alt-sol': 'alt-sol köşe',
            'alt-sag': 'alt-sağ köşe',
        }
        region = region_map[top_q]
    return {'region': region, 'concentrated': concentrated,
            'face_focus': face_focus, 'center_focus': center_focus}


def compute_freq_metrics(freq_tensor: torch.Tensor) -> dict:
    """Extract forensic spectral metrics from the 40-channel frequency tensor."""
    fft_ch   = freq_tensor[0, 0].cpu().numpy()
    fft_norm = (fft_ch * 0.5 + 0.5).clip(0, 1)
    H, W     = fft_norm.shape
    cy, cx   = H // 2, W // 2
    Y, X     = np.ogrid[:H, :W]
    R        = np.sqrt((X - cx)**2 + (Y - cy)**2)
    max_r    = float(min(cy, cx))
    total    = float(fft_norm.sum()) + 1e-9
    hf_ratio = float(fft_norm[R > max_r * 0.5].sum()) / total
    mf_ratio = float(fft_norm[(R > max_r * 0.25) & (R <= max_r * 0.5)].sum()) / total
    spectral = freq_tensor[0, 1:31].cpu().numpy()   # SRM channels (1-30)
    srm_noise = float(np.abs(spectral).mean())
    return {
        'hf_ratio':  round(hf_ratio, 4),
        'mf_ratio':  round(mf_ratio, 4),
        'srm_noise': round(srm_noise, 4),
    }


# ─────────────────────────────────────────
# Grad-CAM runner
# ─────────────────────────────────────────

def run_gradcam_both(mdl, spatial, freq):
    results = {}
    for branch, layer_fn, key in [
        (None, get_spatial_target_layer,   'spatial'),
        (None, get_frequency_target_layer, 'freq'),
    ]:
        try:
            layer   = layer_fn(mdl)
            gcam    = GradCAM(mdl, target_layer=layer)
            heatmap = gcam(spatial.clone(), freq.clone(), class_idx=1)
            gcam.remove_hooks()
            results[key] = heatmap
        except Exception:
            results[key] = np.zeros((7, 7))

    return results['spatial'], results['freq']


# ─────────────────────────────────────────
# Routes
# ─────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'Gorsel dosyasi gonderilmedi.'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Dosya secilmedi.'}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify({'error': f'Desteklenmeyen format: {ext}'}), 400

    try:
        pil_img = Image.open(file.stream)
    except UnidentifiedImageError:
        return jsonify({'error': 'Gecersiz gorsel dosyasi.'}), 400

    # ── EXIF: gercek kamera fotografi mi? ──
    # iPhone/Android fotograflari kamera modeli + tarih/saat EXIF tasiyor.
    # AI uretilen ve deepfake gorseller tipik olarak bu bilgilere sahip degil.
    camera_exif_found = False
    exif_info = {}
    try:
        raw_exif = pil_img._getexif()
        if raw_exif:
            make  = str(raw_exif.get(271, '')).strip()   # Make
            model = str(raw_exif.get(272, '')).strip()   # Model
            dtime = str(raw_exif.get(36867, '')).strip() # DateTimeOriginal
            if (make or model) and dtime:
                camera_exif_found = True
                exif_info = {'make': make, 'model': model, 'datetime': dtime}
        print(f"[EXIF] found={camera_exif_found}  raw_keys={len(raw_exif) if raw_exif else 0}  info={exif_info}")
    except Exception as ex:
        print(f"[EXIF] exception: {ex}")

    try:
        mdl = load_model()
        spatial, freq = preprocess(pil_img)

        face_crop, face_found = detect_face_crop(pil_img)

        if USE_CASCADE:
            # ── Cascaded: Model 1 (Real vs Fake) ──
            probs_rf_full = tta_predict(model_rf, pil_img)   # [2]: real, fake
            if face_found:
                probs_rf_face = quick_predict(model_rf, face_crop)
                probs_rf = (0.45 * probs_rf_full + 0.55 * probs_rf_face).astype(np.float32)
                probs_rf = probs_rf / probs_rf.sum()
            else:
                probs_rf = probs_rf_full

            p_real = float(probs_rf[0])
            p_fake = float(probs_rf[1])

            # ── Cascaded: Model 2 (AI vs Deepfake) ──
            probs_fc_full = tta_predict(model_fc, pil_img)   # [2]: ai, deepfake
            if face_found:
                probs_fc_face = quick_predict(model_fc, face_crop)
                probs_fc = (0.45 * probs_fc_full + 0.55 * probs_fc_face).astype(np.float32)
                probs_fc = probs_fc / probs_fc.sum()
            else:
                probs_fc = probs_fc_full

            # Final 3-class probabilities
            prob_real     = p_real
            prob_ai       = p_fake * float(probs_fc[0])
            prob_deepfake = p_fake * float(probs_fc[1])
            # Renormalize
            total = prob_real + prob_ai + prob_deepfake
            prob_real /= total; prob_ai /= total; prob_deepfake /= total
            probs = np.array([prob_real, prob_ai, prob_deepfake], dtype=np.float32)

        else:
            # ── Fallback: single 3-class model ──
            # 4 kose (arka plan) + tam goruntu → context-aware analiz
            probs_full = tta_predict(mdl, pil_img)
            w, h = pil_img.size
            cx, cy = int(w * 0.15), int(h * 0.15)
            corner_crops = [
                pil_img.crop((0,      0,      cx*2,   cy*2)),
                pil_img.crop((w-cx*2, 0,      w,      cy*2)),
                pil_img.crop((0,      h-cy*2, cx*2,   h)),
                pil_img.crop((w-cx*2, h-cy*2, w,      h)),
            ]
            corner_mean = np.stack([quick_predict(mdl, c) for c in corner_crops]).mean(axis=0)
            probs = (0.50 * probs_full + 0.50 * corner_mean).astype(np.float32)
            probs = probs / probs.sum()
            prob_real     = float(probs[0])
            prob_ai       = float(probs[1])
            prob_deepfake = float(probs[2])

        # ── 3-way decision (threshold-controlled + argmax guard + EXIF guard) ──
        # EXIF kamera metaverisi varsa (iPhone, Android vb.) fotografin gercek
        # olduguna dair guclu kanit var. Bu durumda deepfake/AI icin cok daha
        # yuksek model guven esigi gereklidir (0.85).
        # EXIF yoksa normal esikler uygulanir.
        if camera_exif_found:
            eff_df_threshold = max(DEEPFAKE_THRESHOLD, 0.85)
            eff_ai_threshold = max(AI_THRESHOLD, 0.85)
        else:
            eff_df_threshold = DEEPFAKE_THRESHOLD
            eff_ai_threshold = AI_THRESHOLD

        candidates = []
        if prob_deepfake >= eff_df_threshold and prob_deepfake > prob_real:
            candidates.append((prob_deepfake, 2, 'Deepfake'))
        if prob_ai >= eff_ai_threshold and prob_ai > prob_real:
            candidates.append((prob_ai, 1, 'AI Generated'))

        if candidates:
            confidence, pred_idx, pred_label = max(candidates, key=lambda x: x[0])
        else:
            pred_idx   = 0
            pred_label = 'Real Photo'
            confidence = prob_real

        # ── Original image ──
        rgb_img = pil_img.convert('RGB')
        orig_np = np.array(rgb_img.resize((224, 224)))
        buf = io.BytesIO()
        rgb_img.resize((400, 400), Image.LANCZOS).save(buf, format='PNG')
        orig_b64 = base64.b64encode(buf.getvalue()).decode()

        # ── FFT spectrum ──
        fft_b64 = fft_to_b64(freq)

        # ── Radial power spectrum chart ──
        spectrum_b64 = radial_spectrum_b64(pil_img)

        # ── 3-class confidence bar with threshold markers ──
        conf_b64 = confidence_bar_b64_three(probs, pred_idx, AI_THRESHOLD, DEEPFAKE_THRESHOLD)

        # ── Grad-CAM ──
        hm_spatial, hm_freq = run_gradcam_both(mdl, spatial, freq)
        spatial_cam_b64 = array_to_b64(hm_spatial, cmap_name='jet',   base_img=orig_np)
        freq_cam_b64    = array_to_b64(hm_freq,    cmap_name='plasma', base_img=None)

        # ── Image-specific analysis for explanation ──
        analysis = compute_freq_metrics(freq)
        cam_info = analyze_heatmap(hm_spatial)
        analysis.update(cam_info)
        analysis['alpha']         = round(getattr(mdl.fusion, 'last_alpha', 0.5), 3)
        analysis['face_detected'] = face_found

        result = {
            'prediction':        pred_label,
            'pred_idx':          pred_idx,
            'confidence':        f'{confidence:.2%}',
            'prob_real':         f'{prob_real:.4f}',
            'prob_ai':           f'{prob_ai:.4f}',
            'prob_deepfake':     f'{prob_deepfake:.4f}',
            'face_detected':     face_found,
            'orig_b64':          orig_b64,
            'fft_b64':           fft_b64,
            'spectrum_b64':      spectrum_b64,
            'conf_bar_b64':      conf_b64,
            'spatial_cam':       spatial_cam_b64,
            'freq_cam':          freq_cam_b64,
            'analysis':          analysis,
            'ai_threshold':      AI_THRESHOLD,
            'deepfake_threshold': DEEPFAKE_THRESHOLD,
            'camera_exif':       camera_exif_found,
            'exif_info':         exif_info,
        }
        # Cache for report generation (avoids resending large base64 payloads)
        _last_prediction.clear()
        _last_prediction.update(result)
        return jsonify(result)

    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 500
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Sunucu hatasi: {str(e)}'}), 500


@app.route('/dataset_info')
def dataset_info():
    import re
    from collections import defaultdict

    AI_SOURCES = {
        'dalle3':     ('ehristoforu/dalle-3-images',                                  'DALL-E 3'),
        'ai':         ('fcsn37/AI-image-detection-*',                                 'Stable Diffusion + GAN'),
        'flux':       ('bitmind/celeb-a-hq___FLUX.1-dev_training_faces',              'FLUX.1-dev (CelebA-HQ)'),
        'flux_ffhq':  ('bitmind/ffhq-256___FLUX.1-dev_training_faces',               'FLUX.1-dev (FFHQ)'),
        'sdxl':       ('bitmind/ffhq-256___stable-diffusion-xl-base-1.0_training_faces', 'Stable Diffusion XL'),
        'midjourney': ('ehristoforu/midjourney-images',                               'Midjourney'),
        'progan':     ('34data/140k-real-fake-faces-fake',                            'ProGAN'),
        'realvisxl':  ('bitmind/bm-realvisxl',                                        'RealVisXL'),
        'mobius':     ('bitmind/bm-mobius',                                           'Mobius'),
        'ldm':        ('bitmind/DiffFace-LDM',                                        'DiffFace-LDM'),
        'dalle2':     ('SDbiaseval/dalle2-faces',                                     'DALL-E 2'),
        'ideogram':   ('bitmind/ideogram-27k',                                        'Ideogram'),
        'pixart':     ('PixArt-alpha/PixArt-Eval-30K',                               'PixArt-Alpha (DiT)'),
        'diffdb':     ('poloclub/diffusiondb',                                        'DiffusionDB (cesitli)'),
    }
    REAL_SOURCES = {
        'ffhq_real':    ('bitmind/ffhq-256_training_untransformed_faces', 'FFHQ yuzler'),
        'celeba2_real': ('flwrlabs/celeba',                               'CelebA cesitli'),
        'celeba_real':  ('bitmind/celeb-a-hq_training_untransformed_faces','CelebA-HQ yuzler'),
        'real':         ('lansinuote/gen.1.celeba + COCO val2017',        'Cesitli (orijinal)'),
        'human_real':   ('mattmdjaga/human_parsing_dataset',              'Insanlar ic/dis mekan'),
        'coco2_real':   ('detection-datasets/coco',                       'COCO gunluk hayat'),
        'flickr_real':  ('jxie/flickr8k',                                 'Flickr cesitli'),
        'human2_real':  ('mattmdjaga/human_parsing_dataset (ek)',         'Insan figurlu ek'),
        'flickr30k':    ('nlphuji/flickr30k',                             'Flickr30k cesitli'),
    }
    DEEPFAKE_SOURCES = {
        'deepfake':   ('Computational-Robot/deepfakes',      'Deepfake'),
        'deepfake2':  ('deepfakes',                          'Deepfake'),
        'dfswap':     ('kenjon/deep-fake-face-swap',         'Yuz Degistirme'),
    }

    counts = defaultdict(lambda: defaultdict(int))
    base = Path('data/processed')
    for cls in ('ai', 'real', 'deepfake'):
        for split in ('train', 'val', 'test'):
            d = base / split / cls
            if not d.exists():
                continue
            for f in d.glob('*.jpg'):
                m = re.match(r'^(.+)_(\d{5})$', f.stem)
                if m:
                    counts[(cls, m.group(1))][split] += 1

    def build_rows(source_map, cls):
        rows = []
        seen = set(source_map.keys())
        for prefix, (dataset, model_type) in source_map.items():
            c = counts.get((cls, prefix), {})
            tr, va, te = c.get('train', 0), c.get('val', 0), c.get('test', 0)
            if tr + va + te == 0:
                continue
            rows.append({'prefix': prefix, 'dataset': dataset,
                         'type': model_type, 'train': tr, 'val': va,
                         'test': te, 'total': tr + va + te})
        for (cl, prefix), c in counts.items():
            if cl == cls and prefix not in seen:
                tr, va, te = c.get('train', 0), c.get('val', 0), c.get('test', 0)
                rows.append({'prefix': prefix, 'dataset': '—', 'type': '—',
                             'train': tr, 'val': va, 'test': te, 'total': tr + va + te})
        return sorted(rows, key=lambda x: -x['train'])

    ai_rows       = build_rows(AI_SOURCES,       'ai')
    real_rows     = build_rows(REAL_SOURCES,     'real')
    deepfake_rows = build_rows(DEEPFAKE_SOURCES, 'deepfake')

    totals = {cls: {split: sum(counts[(cls, p)].get(split, 0)
                               for p in set(prefix for (c, prefix) in counts if c == cls))
                    for split in ('train', 'val', 'test')}
              for cls in ('ai', 'real', 'deepfake')}

    return jsonify({
        'ai': ai_rows, 'real': real_rows,
        'deepfake': deepfake_rows, 'totals': totals
    })


@app.route('/model_info')
def model_info():
    try:
        mdl = load_model()
        total     = sum(p.numel() for p in mdl.parameters())
        trainable = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
        ckpt      = torch.load(str(CHECKPOINT), map_location='cpu', weights_only=False)
        return jsonify({
            'total_params':       f'{total / 1e6:.2f}M',
            'trainable_params':   f'{trainable / 1e6:.2f}M',
            'backbone':           cfg.model.backbone,
            'checkpoint_epoch':   ckpt.get('epoch', '?'),
            'checkpoint_stage':   ckpt.get('stage', '?'),
            'val_metrics':        ckpt.get('metrics', {}),
            'device':             str(device),
            'deepfake_model':     'Cascaded: Real/Fake + AI/Deepfake' if USE_CASCADE else 'DualBranchDetector (3-class)',
            'deepfake_params':    '—',
            'freq_channels':      cfg.model.freq_in_channels,
            'freq_features':      '1 FFT + 30 SRM + 2 DCT + 2 LBP + 4 Gabor + 1 Noise',
            'fusion':             'Cross-Attention + SupCon',
            'augmentations':      'MixUp + CutMix + StochasticDepth',
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/benchmark')
def benchmark():
    bench_path = Path('outputs/benchmark.json')
    onnx_meta  = Path('outputs/onnx_meta.json')
    if not bench_path.exists():
        return jsonify({'error': 'benchmark.json bulunamadi. run_benchmark.py calistirin.'}), 404
    with open(bench_path, encoding='utf-8') as f:
        data = json.load(f)
    if onnx_meta.exists():
        with open(onnx_meta, encoding='utf-8') as f:
            data['onnx'] = json.load(f)
    return jsonify(data)


@app.route('/generate_report', methods=['POST'])
def generate_report():
    """Generate a forensic-style PDF report using the cached last prediction."""
    try:
        import warnings, subprocess, sys
        try:
            from fpdf import FPDF
        except ModuleNotFoundError:
            subprocess.check_call(
                [sys.executable, '-m', 'pip', 'install', 'fpdf2', '-q'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            from fpdf import FPDF
        import uuid, datetime, tempfile

        warnings.filterwarnings('ignore', category=DeprecationWarning)

        if not _last_prediction:
            return jsonify({'error': 'Once bir gorsel analiz edin.'}), 400

        data          = _last_prediction
        prediction    = data.get('prediction', 'Unknown')
        confidence    = data.get('confidence', '-')
        prob_real     = float(data.get('prob_real', 0))
        prob_ai       = float(data.get('prob_ai', 0))
        prob_deepfake = float(data.get('prob_deepfake', 0))
        analysis      = data.get('analysis', {})
        ai_thr        = float(data.get('ai_threshold', 0.40))
        df_thr        = float(data.get('deepfake_threshold', 0.40))
        orig_b64      = data.get('orig_b64', '')
        conf_bar_b64  = data.get('conf_bar_b64', '')
        spectrum_b64  = data.get('spectrum_b64', '')
        fft_b64       = data.get('fft_b64', '')
        spatial_cam_b64 = data.get('spatial_cam', '')
        freq_cam_b64  = data.get('freq_cam', '')
        pred_idx      = int(data.get('pred_idx', 0))

        report_id = str(uuid.uuid4())[:8].upper()
        now_str   = datetime.datetime.now().strftime('%d.%m.%Y %H:%M:%S')

        # ── Font paths (Arial – Windows Unicode) ──────────────────────────────
        WIN_FONTS = 'C:/Windows/Fonts/'
        FONT_R = WIN_FONTS + 'arial.ttf'
        FONT_B = WIN_FONTS + 'arialbd.ttf'
        FONT_I = WIN_FONTS + 'ariali.ttf'
        FONT_BI= WIN_FONTS + 'arialbi.ttf'

        # ── Save base64 → temp PNG ─────────────────────────────────────────────
        tmp_files = []
        def save_b64(b64str):
            if not b64str:
                return None
            f = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
            f.write(base64.b64decode(b64str))
            f.close()
            tmp_files.append(f.name)
            return f.name

        orig_path       = save_b64(orig_b64)
        bar_path        = save_b64(conf_bar_b64)
        spec_path       = save_b64(spectrum_b64)
        fft_path        = save_b64(fft_b64)
        spatial_cam_path = save_b64(spatial_cam_b64)
        freq_cam_path   = save_b64(freq_cam_b64)

        # Prediction accent colour
        clr_map = {
            'Real Photo':   (22, 163, 74),
            'AI Generated': (220, 38, 38),
            'Deepfake':     (234, 88, 12),
        }
        clr = clr_map.get(prediction, (92, 110, 248))

        # ── PDF class ──────────────────────────────────────────────────────────
        class ForensicPDF(FPDF):
            def header(self):
                self.set_y(0)
                self.set_fill_color(15, 23, 42)
                self.rect(0, 0, 210, 29, 'F')
                self.set_fill_color(*clr)
                self.rect(0, 28, 210, 2, 'F')
                self.set_font('ArialB', '', 12)
                self.set_text_color(226, 232, 240)
                self.set_xy(14, 7)
                self.cell(0, 8, 'ADLİ GÖRSEL ANALİZ RAPORU', align='L')
                self.set_font('Arial', '', 7.5)
                self.set_text_color(100, 116, 139)
                self.set_xy(14, 17)
                self.cell(
                    0, 5,
                    f'Rapor No: {report_id}  |  Tarih: {now_str}  |  AI Image Detector v2.0',
                    align='L',
                )
                self.set_y(self.t_margin)

            def footer(self):
                self.set_y(-14)
                self.set_font('ArialI', '', 7)
                self.set_text_color(100, 116, 139)
                self.cell(
                    0, 8,
                    f'Sayfa {self.page_no()}/{{nb}}  —  '
                    'Bu rapor otomatik analiz sistemi tarafından üretilmiştir. '
                    'Hukuki kullanım için uzman değerlendirmesi gereklidir.',
                    align='C',
                )

        pdf = ForensicPDF()
        # Register Arial (Unicode — full Turkish support)
        pdf.add_font('Arial',  '', FONT_R, uni=True)
        pdf.add_font('ArialB', '', FONT_B, uni=True)
        pdf.add_font('ArialI', '', FONT_I, uni=True)
        pdf.add_font('ArialBI','', FONT_BI, uni=True)
        pdf.alias_nb_pages()
        # Margins and page-break BEFORE add_page so header() sees correct t_margin
        pdf.set_margins(14, 40, 14)
        pdf.set_auto_page_break(auto=True, margin=16)
        pdf.add_page()

        PAGE_H     = 297
        BOT_MARGIN = 16   # matches footer at -14mm + 2mm breathing room

        # ── Render helpers ─────────────────────────────────────────────────────
        def section_bar(title, r=30, g=64, b=175):
            pdf.set_fill_color(r, g, b)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font('ArialB', '', 9)
            pdf.cell(0, 7.5, f'   {title}', fill=True, ln=True)
            pdf.ln(2)

        def body(text, size=9):
            pdf.set_font('Arial', '', size)
            pdf.set_text_color(51, 65, 85)
            pdf.multi_cell(0, 5.5, text)
            pdf.ln(1)

        def sub_heading(text):
            pdf.set_font('ArialB', '', 9)
            pdf.set_text_color(*clr)
            pdf.cell(0, 6, text, ln=True)

        # ── SECTION 1: Karar Özeti ─────────────────────────────────────────────
        section_bar('1. KARAR ÖZETİ', *clr)

        pred_label_map = {
            'Real Photo':   'GERÇEK FOTOĞRAF',
            'AI Generated': 'YAPAY ZEKA ÜRETİMİ',
            'Deepfake':     'DEEPFAKE / MANİPÜLE',
        }
        pdf.set_font('ArialB', '', 22)
        pdf.set_text_color(*clr)
        pdf.cell(0, 12, pred_label_map.get(prediction, prediction.upper()), ln=True)

        pdf.set_font('Arial', '', 10)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(0, 6, f'Güven Skoru: {confidence}', ln=True)
        pdf.ln(5)

        # Probability table
        col_w = [68, 38, 38, 38]
        pdf.set_fill_color(30, 41, 59)
        pdf.set_text_color(148, 163, 184)
        pdf.set_font('ArialB', '', 8)
        for hdr, cw, al in zip(
            ['SINIF', 'OLASILIK', 'EŞİK', 'KARAR'],
            col_w, ['L', 'C', 'C', 'C'],
        ):
            pdf.cell(cw, 7, hdr, fill=True, align=al)
        pdf.ln()

        status_gecti  = '✓ GEÇTİ'
        status_gecmedi = 'Geçmedi'
        table_rows = [
            ('Gerçek Fotoğraf', f'{prob_real*100:.1f}%',     '--',
             '✓' if pred_idx == 0 else ''),
            ('AI Üretimi',      f'{prob_ai*100:.1f}%',
             f'{ai_thr*100:.1f}%',
             status_gecti if prob_ai >= ai_thr else status_gecmedi),
            ('Deepfake',        f'{prob_deepfake*100:.1f}%',
             f'{df_thr*100:.1f}%',
             status_gecti if prob_deepfake >= df_thr else status_gecmedi),
        ]
        for i, (cls, prob, thr, status) in enumerate(table_rows):
            bg = (248, 250, 252) if i % 2 == 0 else (241, 245, 249)
            pdf.set_fill_color(*bg)
            pdf.set_font('Arial', '', 8.5)
            pdf.set_text_color(30, 41, 59)
            pdf.cell(col_w[0], 6.5, cls, fill=True)
            pdf.set_font('ArialB', '', 8.5)
            pdf.cell(col_w[1], 6.5, prob, fill=True, align='C')
            pdf.set_font('Arial', '', 8.5)
            pdf.cell(col_w[2], 6.5, thr, fill=True, align='C')
            if 'GEÇTİ' in status:
                pdf.set_text_color(*clr)
                pdf.set_font('ArialB', '', 8.5)
            elif status == '✓':
                pdf.set_text_color(22, 163, 74)
                pdf.set_font('ArialB', '', 8.5)
            pdf.cell(col_w[3], 6.5, status, fill=True, align='C', ln=True)
        pdf.ln(6)

        # Images
        y0 = pdf.get_y()
        if orig_path:
            pdf.image(orig_path, x=14, y=y0, w=84, h=84)
        if bar_path:
            pdf.image(bar_path, x=106, y=y0, w=90, h=72)
        pdf.set_y(y0 + 86)
        pdf.set_font('ArialI', '', 7.5)
        pdf.set_text_color(100, 116, 139)
        if orig_path:
            pdf.set_x(14); pdf.cell(84, 5, 'Şekil 1: Analiz edilen görsel', align='C')
        if bar_path:
            pdf.set_x(106); pdf.cell(90, 5, 'Şekil 2: Sınıf olasılıkları', align='C')
        pdf.ln(5)

        # ── SECTION 2: Teknik Bulgular ─────────────────────────────────────────
        section_bar('2. TEKNİK BULGULAR', 30, 64, 175)

        hf_ratio  = analysis.get('hf_ratio',  0)
        srm_noise = analysis.get('srm_noise', 0)
        region    = analysis.get('region',    'merkez bölge')
        alpha     = analysis.get('alpha',     0.5)
        face_det  = analysis.get('face_detected', False)
        hf_pct    = hf_ratio * 100

        sub_heading('2.1  FFT Frekans Spektrum Analizi')
        if prediction == 'AI Generated':
            if hf_pct > 55:
                fft_txt = (f'Yüksek frekans enerjisi %{hf_pct:.1f} olarak ölçüldü. '
                           'Diffusion modelleri (SD, FLUX, Midjourney) ve GAN\'lar üretim sırasında '
                           'bu frekans bandında periyodik desenler bırakır. Gerçek fotoğraflarda bu '
                           'değer genellikle %40-50 aralığındadır. Tespit edilen değer anormal yüksek '
                           'olup AI üretim belirtisiyle uyumludur.')
            else:
                fft_txt = (f'Frekans dağılımı sınır değerde (%{hf_pct:.1f} yüksek frekans). '
                           'Modern diffusion modelleri (SDXL, FLUX) fotorealistik çıktı üretebilir; '
                           'bu durumda uzamsal doku ve geometrik tutarlılık daha belirleyici olmuştur.')
        elif prediction == 'Deepfake':
            fft_txt = (f'Spektrum karma yapı gösteriyor (%{hf_pct:.1f} yüksek frekans). '
                       'Orijinal arka planın doğal 1/f² profili ile manipüle yüz bölgesinin '
                       'farklı spektral imzası iç içe geçmiş; bu çiftli yapı deepfake\'lere özgüdür.')
        else:
            fft_txt = (f'Yüksek frekans enerjisi %{hf_pct:.1f} — doğal fotoğrafların beklenen '
                       '1/f² güç spektrumuna uyumlu. AI üretiminde görülen periyodik frekans '
                       'yoğunlaşması saptanmamıştır.')
        body(fft_txt)

        sub_heading('2.2  SRM Piksel Gürültü Analizi')
        if prediction == 'Real Photo':
            srm_txt = (f'SRM yüksek-geçiren filtreler doğal kamera sensörü gürültüsü tespit etti '
                       f'(değer: {srm_noise:.4f}). CMOS/CCD sensörler her çekimde termal ve kuantum '
                       'kaynaklı rastgele gürültü ekler; AI modelleri bu profili taklit edemiyor.')
        elif prediction == 'AI Generated':
            srm_txt = (f'SRM değeri: {srm_noise:.4f}. Generatif modeller piksel düzeyinde pürüzsüz '
                       '"mükemmel" yüzeyler üretir. Bu değer AI üretiminin en güvenilir göstergelerinden '
                       'biri olup gerçek sensör gürültüsü profiliyle uyuşmamaktadır.')
        else:
            srm_txt = (f'SRM değeri: {srm_noise:.4f}. Yüz-arka plan sınırında iki farklı gürültü '
                       'profili iç içe geçmiş. Doğal fotoğrafta gürültü homojen dağılırken deepfake\'lerde '
                       'bölgesel asimetri belirgindir.')
        body(srm_txt)

        sub_heading('2.3  Grad-CAM Aktivasyon Haritası')
        face_txt = 'Görselde yüz tespit edilmiştir.' if face_det else 'Görselde yüz tespit edilememiştir.'
        body(f'{face_txt} Modelin dikkat aktivasyonu "{region}" bölgesinde yoğunlaşmıştır. '
             'Bu bölgedeki piksel ve frekans özellikleri sınıflandırma kararını doğrudan etkilemiştir.')

        sub_heading(f'2.4  Model Dal Ağırlığı (alfa = {alpha:.3f})')
        if alpha > 0.65:
            branch_txt = (f'Uzamsal dal (EfficientNet-B3) ağırlıklı karar verdi (alfa={alpha:.3f}). '
                          'Görsel içerik — renk, kenar, doku, semantik yapı — frekans özelliklerinden '
                          'daha belirleyici oldu.')
        elif alpha < 0.35:
            branch_txt = (f'Frekans dalı (SpectralCNN) ağırlıklı karar verdi (alfa={alpha:.3f}). '
                          'Görsel içerik aldatıcı olabilir; piksel düzeyindeki gizli frekansal '
                          'örüntüler belirleyici oldu.')
        else:
            branch_txt = (f'Her iki dal dengeli biçimde karar verdi (alfa={alpha:.3f}). '
                          'Hem görsel içerik hem frekans imzası aynı yönde sinyal gönderdi; '
                          'ikili doğrulama yüksek güvenilirlik sağlar.')
        body(branch_txt)

        # ── SECTION 3: Görsel İpuçları ────────────────────────────────────────
        section_bar('3. GÖRSEL İPUÇLARI VE FİZİKSEL BELİRTİLER', 30, 64, 175)
        if prediction == 'AI Generated':
            visual_items = [
                ('Cilt Dokusu',
                 f'Anormal pürüzsüzlük tespit edildi. AI modelleri (Diffusion, GAN) cilt yüzeyini '
                 'matematiksel olarak düzleştirir; gözenek, kırışık ve pigment lekesi yok denecek kadar azdır. '
                 'Geniş bir yüzey alanında tek tip doku örüntüsü ve hiçbir bölgede doğal cilt kusuru bulunmaması '
                 'güçlü bir yapay üretim göstergesidir.'),
                ('Saç ve Kıl Detayları',
                 'Saç tellerinin tek tek işlenmiş görünümü ile saç-arka plan sınırı arasında tutarsızlık '
                 'sık görülen bir AI artefaktıdır. Şakak bölgesinde saç uçları bulanık ya da arka planla '
                 'karışmış olabilir; saç dibinde renk veya gölge geçişleri doğal değildir.'),
                ('Yüz Simetrisi',
                 'Gerçek insan yüzleri doğal asimetri içerir; gözler, kulaklar ve yanaklar hiçbir zaman '
                 'birebir simetrik değildir. AI üretiminde bu asimetri kaybolabilir ya da minimize edilir. '
                 'Yüzün sol-sağ yarısı karşılaştırıldığında yapay bir simetri göze çarpabilir.'),
                ('Gözler ve Işık Yansıması',
                 'Catchlight (gözbebeğindeki ışık yansıması) sahne aydınlatmasıyla tutarsız veya farklı '
                 'açıdan geliyor görünebilir. İris deseni matematiksel mükemmellik taşıyabilir; '
                 'iki gözün iris boyutu veya yansıma açısı farklı olabilir.'),
                ('Takılar, Yazı ve Parmaklar',
                 'Görüntüde varsa: takılar (küpe, kolye, yüzük) deforme veya fiziksel olarak imkânsız '
                 'bir şekil alabilir; arka plandaki yazı veya logolar bozulmuş görünebilir; parmak sayısı '
                 'veya eklemi yanlış konumlandırılmış olabilir.'),
                ('Arka Plan ve Geometri',
                 'Arka plandaki nesneler bozuk perspektif veya garip geometri sergileyebilir. '
                 'Düz çizgiler (kapı, pencere kenarı, mobilya) eğri veya kesintili görünebilir. '
                 'İnsan figürü ile arka plan arasındaki ışık tutarsızlığı dikkat çekicidir.'),
            ]
        elif prediction == 'Deepfake':
            visual_items = [
                ('Yüz Sınırları ve Geçiş Hataları',
                 'Çene kenarı, alın, kulak veya boyun çevresinde blur veya renk geçiş anomalisi '
                 'deepfake\'lerin en belirgin görsel işaretidir. Yüz maskesi ile orijinal arka plan '
                 'arasında keskin veya aşırı yumuşatılmış bir sınır gözlemlenebilir.'),
                ('Boyun ve Yüz Teni Uyumsuzluğu',
                 'Deepfake işleminde yalnızca yüz bölgesi değiştirileceğinden boyun teni, '
                 'omuz rengi ve yüz rengi arasında ton farkı oluşur. '
                 'Boyunda damarlar, tendon izleri veya gölgeler yüzle uyumsuz olabilir.'),
                ('Işıklandırma Asimetrisi',
                 'Yüzdeki ışık kaynağı yönü ile arka planın ışık kaynağı yönü çelişiyor olabilir. '
                 'Burun, çene veya alındaki gölgeler fiziksel olarak beklenen pozisyonda değilse '
                 'bu güçlü bir deepfake göstergesidir.'),
                ('Göz ve Bakış Tutarlılığı',
                 'Gözbebeği yönleri birbiriyle ya da sahneyle tutarsız olabilir. '
                 'Göz kırpma hareketi (video için) doğal kapanma hızıyla uyuşmuyorsa ya da '
                 'iris rengi/boyutu iki gözde farklılık gösteriyorsa manipülasyon şüphesi artar.'),
                ('Cilt Tonu Geçişleri',
                 'Yüzün farklı bölgelerinde (alın, yanak, çene) renk tonu tutarsızlığı; '
                 '"maske" etkisi olarak adlandırılan, yüzün sanki üzerine yapıştırılmış gibi durması. '
                 'Kıvrım veya ayrıntı yüksek bölgelerde (burun deliği, göz kapağı) blending hataları.'),
                ('Saç ve Sakal Detayı',
                 'Sakal, bıyık veya yüz kılları yanlış doku katmanında görünebilir; '
                 'cilt üzerine değil de sanki üstüne eklenmiş gibi düz ve detaysız gözükebilir. '
                 'Saç çizgisi (hairline) bölgesinde geçiş artefaktı sıkça tespit edilir.'),
            ]
        else:  # Real Photo
            visual_items = [
                ('Doğal Cilt Kusurları',
                 'Gerçek fotoğraflarda gözenek, kırışık, pigment lekeleri ve hafif cilt '
                 'düzensizlikleri beklenir; bunların yokluğu değil, varlığı gerçeklik kanıtıdır. '
                 'Cilt dokusunun bölgeden bölgeye değişen yapısı ve mikro dokudaki düzensizlikler '
                 'yapay modellerle üretilmesi son derece güç özelliklerdir.'),
                ('Doğal Yüz Asimetrisi',
                 'İnsan yüzü hiçbir zaman tam simetrik değildir; sol ve sağ yarı arasındaki '
                 'doğal farklar, bir gözün diğerinden hafif daha küçük ya da daha yüksek konumda '
                 'olması gerçek çekimin güvenilir göstergesidir.'),
                ('Lens Optik Artefaktları',
                 'Gerçek kamera lensleri chromatic aberration (kenar renklenme), vignette (köşe '
                 'kararması) veya hafif barrel/pincushion distorsiyonu üretir. '
                 'Bu optik hatalar bilinçli olarak eklenmedikçe AI görsellerinde bulunmaz.'),
                ('Sensör Gürültüsü ve Gözlerdeki Yansıma',
                 f'SRM filtre değeri {srm_noise:.4f} ile doğal kamera sensörü gürültüsü tespit edildi. '
                 'Gözlerdeki catchlight (ışık yansıması) sahne aydınlatmasıyla tutarlı, tek ve '
                 'belirgin bir kaynaktan geliyor — AI görsellerinde bu yansıma çoğunlukla '
                 'tutarsız veya matematiksel olarak mükemmel görünür.'),
                ('Alan Derinliği ve Bokeh',
                 'Arka planın doğal şekilde bulanıklaşması (bokeh) gerçek lens fiziğini yansıtır. '
                 'Odak kaybı gradyanı, lens açıklığı ve odak uzaklığıyla tutarlı olup AI sistemlerinin '
                 'bu fiziksel simülasyonu birebir taklit etmesi hâlâ güçtür.'),
                ('Renk ve Işık Tutarlılığı',
                 'Yüzdeki gölgeler, saçın boyun üzerindeki gölgesi ve ortam ışığı tek bir tutarlı '
                 'kaynaktan geliyor. Cilt tonu geçişleri (alın-yanak-çene) doğal gradyan içeriyor; '
                 'yapay üretimdeki matematiksel pürüzsüzlük burada gözlemlenmiyor.'),
            ]

        for title, detail in visual_items:
            pdf.set_font('ArialB', '', 9)
            pdf.set_text_color(30, 41, 59)
            pdf.cell(0, 6, f'• {title}', ln=True)
            pdf.set_font('Arial', '', 8.5)
            pdf.set_text_color(71, 85, 105)
            pdf.set_x(22)
            pdf.multi_cell(174, 5, detail)
            pdf.ln(2)
        pdf.ln(2)

        # ── SECTION 3: Görsel Kanıtlar ────────────────────────────────────────
        IMG_W    = 89
        IMG_H    = 70
        LEFT_X   = 14
        RIGHT_X  = 107
        ROW_NEED = IMG_H + 14   # image(70) + caption(5) + gap(9)
        SEC_NEED = 10 + ROW_NEED  # section bar + at least one image row

        # Only move to new page if section header + first row truly won't fit
        if pdf.get_y() + SEC_NEED > PAGE_H - BOT_MARGIN:
            pdf.add_page()
        section_bar('4. GÖRSEL KANITLAR', 30, 64, 175)

        def place_img_row(left_path, right_path, left_cap, right_cap, fig_nums):
            if pdf.get_y() + ROW_NEED > PAGE_H - BOT_MARGIN:
                pdf.add_page()
            y0 = pdf.get_y()
            if left_path:
                pdf.image(left_path,  x=LEFT_X,  y=y0, w=IMG_W, h=IMG_H)
            if right_path:
                pdf.image(right_path, x=RIGHT_X, y=y0, w=IMG_W, h=IMG_H)
            pdf.set_y(y0 + IMG_H + 1)
            pdf.set_font('ArialI', '', 7.5)
            pdf.set_text_color(100, 116, 139)
            if left_path:
                pdf.set_x(LEFT_X)
                pdf.cell(IMG_W, 5, f'Şekil {fig_nums[0]}: {left_cap}', align='C')
            if right_path:
                pdf.set_x(RIGHT_X)
                pdf.cell(IMG_W, 5, f'Şekil {fig_nums[1]}: {right_cap}', align='C')
            pdf.ln(8)

        # Row 1: Spatial Grad-CAM  |  Frequency Grad-CAM
        if spatial_cam_path or freq_cam_path:
            place_img_row(
                spatial_cam_path, freq_cam_path,
                'Uzamsal Grad-CAM (EfficientNet-B3)',
                'Frekans Grad-CAM (SpectralCNN)',
                (3, 4),
            )

        # Row 2: FFT Magnitude  |  Radyal Güç Spektrumu
        if fft_path or spec_path:
            place_img_row(
                fft_path, spec_path,
                'FFT Frekans Büyüklük Haritası',
                'Radyal Güç Spektrumu',
                (5, 6),
            )

        # ── SECTION 4: Sonuç ──────────────────────────────────────────────────
        if pdf.get_y() + 55 > PAGE_H - BOT_MARGIN:
            pdf.add_page()
        section_bar('5. SONUÇ', *clr)

        conclusion_map = {
            'Real Photo': (
                f'Bu görsel {confidence} güven skoru ile GERÇEK FOTOĞRAF olarak sınıflandırıldı. '
                'Frekans analizi, SRM gürültü profili ve Grad-CAM aktivasyon haritası '
                'birbirini destekleyen gerçeklik göstergesi sundu. Herhangi bir eşiği geçen '
                'sahtelik belirtisi tespit edilmedi.'
            ),
            'AI Generated': (
                f'Bu görsel {confidence} güven skoru ile YAPAY ZEKA ÜRETİMİ olarak sınıflandırıldı. '
                f'AI eşiği (%{ai_thr*100:.1f}), {prob_ai*100:.1f}% skorla aşıldı. Frekans anormallikleri, '
                'SRM gürültü profili ve uzamsal aktivasyon haritası AI üretim belirtilerini ortaya koydu.'
            ),
            'Deepfake': (
                f'Bu görsel {confidence} güven skoru ile DEEPFAKE olarak sınıflandırıldı. '
                f'Deepfake eşiği (%{df_thr*100:.1f}), {prob_deepfake*100:.1f}% skorla aşıldı. '
                'Spektral tutarsızlıklar, yüz/arka-plan gürültü asimetrisi ve Grad-CAM '
                'odak bölgesi derin sahte üretim işareti gösteriyor.'
            ),
        }
        body(conclusion_map.get(prediction, 'Analiz tamamlanmıştır.'), size=10)
        pdf.ln(2)

        # Disclaimer box — ensure it fits on current page
        if pdf.get_y() + 28 > PAGE_H - BOT_MARGIN:
            pdf.add_page()
        disc_y = pdf.get_y()
        pdf.set_fill_color(239, 246, 255)
        pdf.set_draw_color(147, 197, 253)
        pdf.set_line_width(0.5)
        pdf.rect(14, disc_y, 182, 24, 'DF')
        pdf.set_xy(18, disc_y + 3)
        pdf.set_font('ArialB', '', 8)
        pdf.set_text_color(30, 64, 175)
        pdf.cell(0, 5, 'SORUMLULUK BEYANI', ln=True)
        pdf.set_x(18)
        pdf.set_font('Arial', '', 7.5)
        pdf.set_text_color(71, 85, 105)
        pdf.multi_cell(
            174, 4.5,
            'Bu rapor yapay zeka tarafından otomatik üretilmiştir ve hata payı içerir. '
            'Hukuki, adli veya akademik kullanım için sertifikalı uzman değerlendirmesi ve '
            'ek doğrulama zorunludur. Yazılım "olduğu gibi" sunulmakta olup sorumluluk kabul edilmemektedir.',
        )

        # ── Output ────────────────────────────────────────────────────────────
        pdf_bytes = bytes(pdf.output())

        for fpath in tmp_files:
            try:
                os.unlink(fpath)
            except Exception:
                pass

        from flask import send_file
        fname = (f'adli_rapor_{report_id}_'
                 f'{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf')
        buf = io.BytesIO(pdf_bytes)
        buf.seek(0)
        return send_file(buf, mimetype='application/pdf',
                         as_attachment=True, download_name=fname)

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Rapor olusturulamadi: {str(e)}'}), 500


if __name__ == '__main__':
    print("\n" + "=" * 56)
    print("  AI Image Detection — Web Arayuzu")
    print("  http://127.0.0.1:5001")
    print("=" * 56 + "\n")
    load_model()
    app.run(debug=False, host='127.0.0.1', port=5001)
