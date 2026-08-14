"""
Dataset module with dual-input support: spatial (RGB) + frequency (FFT magnitude).

WHY FFT?
AI-generated images leave systematic artifacts in the frequency domain.
GANs and diffusion models optimize pixel-space loss functions that do NOT
penalize unnatural frequency distributions.  This causes characteristic
spectral "fingerprints" — e.g., GAN checkerboard artifacts manifest as
periodic spikes in the 2D DFT magnitude, while diffusion models show
unusual energy concentration at mid-to-high frequencies due to the
progressive denoising schedule.  A spatial CNN alone can miss these
patterns; a frequency-domain branch captures them directly.
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import random
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, List

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import cv2
import albumentations as A
from scipy.fftpack import dct as scipy_dct

from .config import cfg


# ---------------------------------------------------------------------------
# FaceAwareCrop
# ---------------------------------------------------------------------------

class FaceAwareCrop:
    """
    Face-aware crop with precomputed cache support.

    Priority:
      1. Precomputed cache (data/face_box_cache.json) — zero latency,
         generated once by precompute_crops.py before training.
      2. Live MediaPipe Tasks API → Haar fallback — used when cache is
         absent or the path is not yet in the cache.

    Cache key = path relative to data/processed/ with forward slashes,
    matching the manifest 'path' column (e.g. "train/ai/foo_00001.jpg").
    Cache value = [x, y, w, h] in pixels or null (face not found).

    Pickling: _cache (plain dict) is picklable and sent to DataLoader workers.
    C++ objects (haar, _mp_det) are excluded and re-created per worker.
    """

    _CACHE_FILE = Path(__file__).parent.parent / "data" / "face_box_cache.json"
    _DATA_ROOT  = Path(__file__).parent.parent / "data" / "processed"

    def __init__(
        self,
        tflite_path: str,
        confidence: float = 0.4,
        padding: float = 0.35,
    ):
        self.tflite_path = str(tflite_path)
        self.confidence  = confidence
        self.padding     = padding

        # Load precomputed cache — dict is picklable, workers share it
        self._cache: Optional[dict] = None
        if self._CACHE_FILE.exists():
            import json
            with open(self._CACHE_FILE, encoding="utf-8") as f:
                self._cache = json.load(f)
            print(f"[FaceAwareCrop] Cache yuklendi: {len(self._cache):,} kayit")

        self._init_detectors()

    def _init_detectors(self):
        """Init live detectors (C++ objects, re-created in each worker)."""
        self.haar    = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._mp_det = self._init_mediapipe()

    def _init_mediapipe(self):
        if not Path(self.tflite_path).exists():
            return None
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
            base_opts = mp_python.BaseOptions(model_asset_path=self.tflite_path)
            opts = mp_vision.FaceDetectorOptions(
                base_options=base_opts,
                min_detection_confidence=self.confidence,
            )
            return mp_vision.FaceDetector.create_from_options(opts)
        except Exception as e:
            print(f"[FaceAwareCrop] MediaPipe init failed ({e}), Haar only.")
            return None

    # ── Pickling: cache dict is fine; C++ objects must be excluded ──────────
    def __getstate__(self):
        state = self.__dict__.copy()
        state["haar"]    = None
        state["_mp_det"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._init_detectors()

    # ── Cache lookup ─────────────────────────────────────────────────────────
    def _cache_lookup(self, img_path: Path) -> Optional[tuple]:
        """
        Returns:
          tuple (x,y,w,h) — face box from cache
          False           — cache says no face found
          None            — not in cache, run live detection
        """
        if self._cache is None:
            return None
        try:
            key = str(img_path.relative_to(self._DATA_ROOT)).replace("\\", "/")
        except ValueError:
            return None
        if key not in self._cache:
            return None
        val = self._cache[key]
        return tuple(val) if val is not None else False

    # ── Live detection ───────────────────────────────────────────────────────
    def _detect_live(self, pil_img: Image.Image) -> Optional[tuple]:
        img_np = np.array(pil_img.convert("RGB"))
        box = None

        if self._mp_det is not None:
            try:
                import mediapipe as mp
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_np)
                results = self._mp_det.detect(mp_img)
                if results.detections:
                    best = max(results.detections, key=lambda d: d.categories[0].score)
                    bb   = best.bounding_box
                    box  = (bb.origin_x, bb.origin_y, bb.width, bb.height)
            except Exception:
                pass

        if box is None:
            gray  = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            faces = self.haar.detectMultiScale(
                gray, scaleFactor=1.05, minNeighbors=3,
                minSize=(20, 20), flags=cv2.CASCADE_SCALE_IMAGE,
            )
            if len(faces) > 0:
                box = tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))

        return box

    # ── Apply crop ───────────────────────────────────────────────────────────
    def _apply_box(self, pil_img: Image.Image, box: tuple) -> Tuple[Image.Image, bool]:
        iw, ih = pil_img.size
        x, y, w, h = box
        pad_x, pad_y = int(w * self.padding), int(h * self.padding)
        x1 = max(0, x - pad_x);  y1 = max(0, y - pad_y)
        x2 = min(iw, x + w + pad_x);  y2 = min(ih, y + h + pad_y)
        crop = pil_img.crop((x1, y1, x2, y2))
        if crop.size[0] < 32 or crop.size[1] < 32:
            return pil_img, False
        return crop, True

    # ── Public interface ─────────────────────────────────────────────────────
    def __call__(
        self,
        pil_img: Image.Image,
        img_path: Optional[Path] = None,
    ) -> Tuple[Image.Image, bool]:
        """Returns (cropped_pil, face_found).

        img_path: absolute Path used for cache lookup.  If None or not in
        cache, falls back to live MediaPipe/Haar detection.
        """
        box = self._cache_lookup(img_path) if img_path is not None else None

        if box is False:         # cache says: no face in this image
            return pil_img, False
        if box is None:          # not in cache → live detection
            box = self._detect_live(pil_img)
        if box is None:
            return pil_img, False

        return self._apply_box(pil_img, box)


def compute_gabor_features(image_np: np.ndarray) -> np.ndarray:
    """
    Gabor filter bank for texture analysis (practical GLCM alternative).

    4 orientations × 1 scale → 4 spatial channels.
    AI generators produce unnaturally regular or unnaturally smooth textures;
    Gabor energy maps reveal periodicity and directionality anomalies that
    SRM/LBP miss (SRM is noise-sensitive, LBP is scale-local).

    Returns: [H, W, 4] float32 in [0, 1]
    """
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
    result = []
    for theta in [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]:
        kernel = cv2.getGaborKernel(
            (21, 21), sigma=3.0, theta=theta, lambd=8.0,
            gamma=0.5, psi=0.0, ktype=cv2.CV_32F,
        )
        resp = np.abs(cv2.filter2D(gray, cv2.CV_32F, kernel))
        lo, hi = resp.min(), resp.max()
        resp = (resp - lo) / (hi - lo + 1e-8)
        result.append(resp)
    return np.stack(result, axis=-1).astype(np.float32)   # [H, W, 4]


def compute_noise_residual(image_np: np.ndarray) -> np.ndarray:
    """
    Gaussian high-pass noise residual.

    Camera sensors leave a characteristic PRNU (Photo Response Non-Uniformity)
    noise pattern that is absent in AI-generated images.  Even ignoring PRNU,
    diffusion/GAN outputs have distinctly smooth or structured noise compared to
    real-world shot noise and sensor read noise.

    residual = gray − GaussianBlur(gray, σ=1)

    Returns: [H, W, 1] float32 in [0, 1]
    """
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    smoothed = cv2.GaussianBlur(gray, (5, 5), 1.0)
    noise = gray - smoothed
    lo, hi = noise.min(), noise.max()
    if hi - lo > 1e-8:
        noise = (noise - lo) / (hi - lo)
    else:
        noise = np.zeros_like(noise)
    return noise[:, :, np.newaxis].astype(np.float32)     # [H, W, 1]


# ---------------------------------------------------------------------------
# FFT preprocessing
# ---------------------------------------------------------------------------

def _build_srm_kernels() -> list:
    """
    30 SRM (Steganalysis Rich Model) kernels organized in 8 groups.
    Returns list of (kernel, scale) tuples.

    Groups:
      G1 ( 4): 3x3 first-order directional   — coarse noise direction
      G2 ( 4): 3x3 second-order directional  — 2nd derivative residuals
      G3 ( 4): 3x3 Laplacian variants        — isotropic noise amplifiers
      G4 ( 4): 5x5 first-order directional   — larger-scale gradients
      G5 ( 4): 5x5 4th-order                 — GAN checkerboard sensitivity
      G6 ( 4): 5x5 cross/ring/complex        — periodic artifact patterns
      G7 ( 4): 3x3 edge (Prewitt/emboss)     — boundary artifact detection
      G8 ( 2): 5x5 third-order               — cubic residuals
    """
    z = np.float32
    K = []

    # G1: 3x3 first-order directional (4)
    K.append((np.array([[0,0,0],[-1,0,1],[0,0,0]], z), 2.0))   # H1
    K.append((np.array([[0,-1,0],[0,0,0],[0,1,0]], z), 2.0))   # V1
    K.append((np.array([[0,0,-1],[0,0,0],[1,0,0]], z), 2.0))   # D1
    K.append((np.array([[-1,0,0],[0,0,0],[0,0,1]], z), 2.0))   # AD1

    # G2: 3x3 second-order directional (4)
    K.append((np.array([[0,0,0],[-1,2,-1],[0,0,0]], z), 2.0))  # H2
    K.append((np.array([[0,-1,0],[0,2,0],[0,-1,0]], z), 2.0))  # V2
    K.append((np.array([[0,0,-1],[0,2,0],[-1,0,0]], z), 2.0))  # D2
    K.append((np.array([[-1,0,0],[0,2,0],[0,0,-1]], z), 2.0))  # AD2

    # G3: 3x3 Laplacian variants (4)
    K.append((np.array([[0,-1,0],[-1,4,-1],[0,-1,0]], z), 4.0))          # Lap4
    K.append((np.array([[-1,-1,-1],[-1,8,-1],[-1,-1,-1]], z), 8.0))      # Lap8
    K.append((np.array([[1,-2,1],[-2,4,-2],[1,-2,1]], z), 4.0))          # LoG
    K.append((np.array([[-1,2,-1],[2,-4,2],[-1,2,-1]], z), 4.0))         # ILoG

    # G4: 5x5 first-order directional (4)
    h4 = np.zeros((5,5), z); h4[2] = [-2,-1,0,1,2]
    v4 = h4.T.copy()
    d4 = np.zeros((5,5), z)
    for i,v in enumerate([-2,-1,0,1,2]): d4[i,i] = v
    ad4 = np.fliplr(d4.copy())
    K.append((h4,  10.0))
    K.append((v4,  10.0))
    K.append((d4,  10.0))
    K.append((ad4, 10.0))

    # G5: 5x5 4th-order (4)
    h5 = np.zeros((5,5), z); h5[2] = [1,-4,6,-4,1]
    v5 = h5.T.copy()
    d5 = np.zeros((5,5), z)
    for i,v in enumerate([1,-4,6,-4,1]): d5[i,i] = v
    ad5 = np.fliplr(d5.copy())
    K.append((h5,  6.0))
    K.append((v5,  6.0))
    K.append((d5,  6.0))
    K.append((ad5, 6.0))

    # G6: 5x5 cross / ring / complex (4)
    cross5 = np.array([[0,0,-1,0,0],[0,0,-1,0,0],[-1,-1,8,-1,-1],[0,0,-1,0,0],[0,0,-1,0,0]], z)
    ring5  = np.array([[-1,-1,-1,-1,-1],[-1,1,1,1,-1],[-1,1,8,1,-1],[-1,1,1,1,-1],[-1,-1,-1,-1,-1]], z)
    mh5    = np.array([[0,0,-1,0,0],[0,-1,-2,-1,0],[-1,-2,16,-2,-1],[0,-1,-2,-1,0],[0,0,-1,0,0]], z)
    # compass (NW→SE energy)
    comp5  = np.zeros((5,5), z)
    for i in range(5):
        for j in range(5):
            if i + j < 4:  comp5[i,j] = -1.0
            elif i + j > 4: comp5[i,j] =  1.0
    K.append((cross5, 8.0))
    K.append((ring5,  8.0))
    K.append((mh5,   16.0))
    K.append((comp5,  8.0))

    # G7: 3x3 edge / emboss (4)
    K.append((np.array([[-1,-1,-1],[0,0,0],[1,1,1]], z), 3.0))   # Prewitt-H
    K.append((np.array([[-1,0,1],[-1,0,1],[-1,0,1]], z), 3.0))   # Prewitt-V
    K.append((np.array([[-1,-1,0],[-1,0,1],[0,1,1]], z), 2.0))   # Emboss1
    K.append((np.array([[0,-1,-1],[1,0,-1],[1,1,0]], z), 2.0))    # Emboss2

    # G8: 5x5 third-order (2)
    h8 = np.zeros((5,5), z); h8[2,:4] = [1,-3,3,-1]
    v8 = h8.T.copy()
    K.append((h8, 3.0))
    K.append((v8, 3.0))

    assert len(K) == 30, f"Expected 30 SRM kernels, got {len(K)}"
    return K


# Pre-build kernels once at import time (avoid rebuilding every sample)
_SRM_KERNELS = _build_srm_kernels()


def compute_srm_residuals(image_np: np.ndarray) -> np.ndarray:
    """
    Apply 30 SRM (Steganalysis Rich Model) filters to the grayscale channel.

    Covers first/second/third/fourth-order residuals in 4 directions at two
    spatial scales (3x3 and 5x5), plus cross/ring patterns that are sensitive
    to GAN checkerboard artifacts and JPEG block boundaries.

    Returns: [H, W, 30] float32 clipped to [-1, 1]
    """
    img  = image_np.astype(np.float32) / 255.0
    gray = 0.299*img[:,:,0] + 0.587*img[:,:,1] + 0.114*img[:,:,2]

    residuals = []
    for kernel, scale in _SRM_KERNELS:
        r = cv2.filter2D(gray, -1, kernel / scale)
        residuals.append(np.clip(r * 5.0, -1.0, 1.0))

    return np.stack(residuals, axis=-1).astype(np.float32)  # [H, W, 30]


def compute_dct_features(image_np: np.ndarray) -> np.ndarray:
    """
    Block DCT analysis for JPEG compression artifact detection.

    JPEG encodes images in 8×8 blocks using DCT.  Real photos processed
    through phone cameras or social media go through JPEG re-compression,
    creating characteristic energy patterns in the high-frequency DCT
    coefficients and visible discontinuities at 8-pixel block boundaries.
    AI-generated images have distinctly different block-DCT profiles.

    Returns: [H, W, 2] float32 in [0, 1]
      ch-0: per-block high-frequency DCT energy (log-scaled, resized to H×W)
      ch-1: 8-pixel boundary discontinuity map (JPEG blocking score)
    """
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
    H, W  = gray.shape
    bs    = 8

    # ── Channel 0: block high-frequency DCT energy ────────────────────────
    H_pad = ((H + bs - 1) // bs) * bs
    W_pad = ((W + bs - 1) // bs) * bs
    gray_pad = np.pad(gray, ((0, H_pad - H), (0, W_pad - W)), mode='reflect')

    # Vectorised block DCT via two 1-D DCTs
    blocks = gray_pad.reshape(H_pad // bs, bs, W_pad // bs, bs)
    dct_b  = scipy_dct(scipy_dct(blocks, axis=1, norm='ortho'), axis=3, norm='ortho')
    dct_b  = dct_b.transpose(0, 2, 1, 3)          # (nb_h, nb_w, bs, bs)

    # High-freq energy: exclude DC (0,0) and near-DC (rows/cols 0-1)
    hf_energy = np.log1p((dct_b[:, :, 2:, 2:] ** 2).sum(axis=(-1, -2)))  # (nb_h, nb_w)
    hf_map    = np.repeat(np.repeat(hf_energy, bs, axis=0), bs, axis=1)[:H, :W]

    # ── Channel 1: 8-pixel blocking boundary score ────────────────────────
    h_diff  = np.abs(gray[:, 1:] - gray[:, :-1])   # (H, W-1)
    v_diff  = np.abs(gray[1:, :] - gray[:-1, :])   # (H-1, W)

    block_h = np.zeros((H, W), np.float32)
    block_v = np.zeros((H, W), np.float32)
    for j in range(bs - 1, W - 1, bs):
        block_h[:, j] = h_diff[:, j]
    for i in range(bs - 1, H - 1, bs):
        block_v[i, :] = v_diff[i, :]
    blocking_map = (block_h + block_v) * 0.5

    # ── Normalize both channels to [0, 1] ─────────────────────────────────
    for ch in (hf_map, blocking_map):
        lo, hi = ch.min(), ch.max()
        if hi - lo > 1e-8:
            ch[:] = (ch - lo) / (hi - lo)

    return np.stack([hf_map, blocking_map], axis=-1).astype(np.float32)  # [H, W, 2]


def compute_lbp_features(image_np: np.ndarray) -> np.ndarray:
    """
    Local Binary Pattern (LBP) texture features.

    LBP encodes local texture by comparing each pixel to its circular
    neighbours.  AI generators and deepfakes produce characteristic
    texture inconsistencies (over-smooth skin, unnatural hair strands,
    blurring at manipulation boundaries) that appear as anomalies in
    LBP codes invisible to FFT/SRM.

    Two scales are computed:
      ch-0: radius=1, 8 neighbours — fine-grained (pixel-level) texture
      ch-1: radius=2, 8 neighbours — coarser texture patterns

    Returns: [H, W, 2] float32 in [0, 1]
    """
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY).astype(np.float32)

    def _lbp(g: np.ndarray, offsets) -> np.ndarray:
        code = np.zeros_like(g)
        for bit, (dy, dx) in enumerate(offsets):
            shifted = np.roll(np.roll(g, dy, axis=0), dx, axis=1)
            code += (g >= shifted).astype(np.float32) * float(1 << bit)
        return code / 255.0  # [0, 1]

    r1_offsets = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
    r2_offsets = [(-2,-2),(-2,0),(-2,2),(0,2),(2,2),(2,0),(2,-2),(0,-2)]

    return np.stack([_lbp(gray, r1_offsets), _lbp(gray, r2_offsets)], axis=-1).astype(np.float32)


def compute_fft_magnitude(image_np: np.ndarray) -> np.ndarray:
    """
    Compute the 2D DFT of the luminance channel and return the
    log-scaled, normalised magnitude spectrum.

    Steps:
      1. Convert RGB → grayscale (luminance only; chroma is less revealing)
      2. Apply Hanning window to suppress spectral leakage at borders
      3. 2D FFT → shift DC to centre
      4. Log(1 + |F|) to compress dynamic range
      5. Min-max normalise to [0, 1]

    Args:
        image_np: HxWx3 uint8 NumPy array (RGB)

    Returns:
        HxW float32 NumPy array in [0, 1]
    """
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY).astype(np.float32)

    h, w = gray.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    gray_windowed = gray * win

    fft = np.fft.fft2(gray_windowed)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.log1p(np.abs(fft_shift))

    mag_min, mag_max = magnitude.min(), magnitude.max()
    if mag_max - mag_min > 1e-8:
        magnitude = (magnitude - mag_min) / (mag_max - mag_min)
    else:
        magnitude = np.zeros_like(magnitude)

    return magnitude.astype(np.float32)   # HxW


# ---------------------------------------------------------------------------
# Albumentations train pipeline
# ---------------------------------------------------------------------------

def get_albumentations_train_transform(size: int = 224) -> A.Compose:
    """
    Albumentations augmentation pipeline for training.

    Augmentations are ordered from geometric (coarse) to pixel-level (fine)
    so geometric transforms don't corrupt noise patterns added earlier.

    Key additions over the old torchvision pipeline:
      - ImageCompression: simulates JPEG re-compression that deepfakes/AI
        images go through when shared on social media; forces the model to
        learn compression-invariant features.
      - ISONoise / GaussNoise: sensor noise robustness.
      - CoarseDropout: random region masking, prevents over-reliance on
        any single spatial region.
      - CLAHE: local contrast normalisation, helps with over/under-exposed shots.
      - Downscale: simulates low-resolution upscaled images.
    """
    return A.Compose([
        # ── Geometric ─────────────────────────────────────────────────────
        A.RandomResizedCrop(size=(size, size), scale=(0.7, 1.0), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.Rotate(limit=15, p=0.4),

        # ── Compression — gercek dunya: sosyal medya / cok turlu sikistirma ──
        A.ImageCompression(quality_range=(30, 95), p=0.75),

        # ── Noise ──────────────────────────────────────────────────────────
        A.OneOf([
            A.GaussNoise(p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
            A.MultiplicativeNoise(multiplier=(0.92, 1.08), p=1.0),
        ], p=0.45),

        # ── Blur / Sharpen / Motion ────────────────────────────────────────
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.Sharpen(alpha=(0.2, 0.5), lightness=(0.8, 1.2), p=1.0),
            A.MotionBlur(blur_limit=(3, 7), p=1.0),
        ], p=0.30),

        # ── Color / Intensity ──────────────────────────────────────────────
        A.ColorJitter(
            brightness=0.3, contrast=0.3, saturation=0.25, hue=0.06, p=0.6
        ),
        A.RandomGamma(gamma_limit=(75, 125), p=0.3),
        A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=0.2),
        A.ToGray(p=0.05),
        A.RandomToneCurve(scale=0.15, p=0.3),

        # ── Lens / Camera artefacts ────────────────────────────────────────
        A.ChromaticAberration(primary_distortion_limit=0.05, secondary_distortion_limit=0.05, p=0.2),

        # ── Downscale (simulates low-res upscale artefacts) ────────────────
        A.Downscale(scale_range=(0.5, 0.9), p=0.2),

        # ── Masking ────────────────────────────────────────────────────────
        A.CoarseDropout(
            num_holes_range=(1, 5),
            hole_height_range=(8, 28),
            hole_width_range=(8, 28),
            p=0.3,
        ),
    ])


# ---------------------------------------------------------------------------
# Torchvision val/test pipeline (kept for app.py inference compatibility)
# ---------------------------------------------------------------------------

def get_deepfake_extra_transform() -> A.Compose:
    """
    Extra augmentation applied only to deepfake-class samples during training.
    Simulates H.264/H.265 video compression artifacts that appear in deepfake
    videos when frames are extracted — the model must learn compression-invariant
    facial manipulation features rather than relying on clean-image cues.
    """
    return A.Compose([
        A.ImageCompression(quality_range=(30, 80), p=0.85),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.Downscale(scale_range=(0.4, 0.75), p=1.0),
        ], p=0.65),
        A.RandomBrightnessContrast(
            brightness_limit=0.15, contrast_limit=0.15, p=0.4
        ),
    ])


def get_spatial_transforms(split: str) -> transforms.Compose:
    """Returns torchvision transforms. Train split is kept for back-compat
    but AIDetectionDataset uses albumentations internally for training."""
    mean, std = cfg.data.mean, cfg.data.std
    size = cfg.data.image_size

    if split == "train":
        return transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])


class FFTTransform:
    """Callable that converts a PIL Image → FFT magnitude tensor (1xHxW)."""

    def __init__(self, size: int = 224):
        self.size = size
        self.resize = transforms.Resize((size, size))

    def __call__(self, pil_img: Image.Image) -> torch.Tensor:
        # Resize spatial to full size, freq to half size (112) for speed
        freq_size = self.size // 2
        freq_resize = transforms.Resize((freq_size, freq_size))
        img_np = np.array(freq_resize(pil_img).convert("RGB"))
        magnitude  = compute_fft_magnitude(img_np)
        fft_t      = (torch.from_numpy(magnitude).unsqueeze(0) - 0.5) / 0.5
        srm_t      = torch.from_numpy(compute_srm_residuals(img_np).transpose(2, 0, 1))
        dct_t      = torch.from_numpy(compute_dct_features(img_np).transpose(2, 0, 1))
        lbp_t      = torch.from_numpy(compute_lbp_features(img_np).transpose(2, 0, 1))
        gabor_t    = torch.from_numpy(compute_gabor_features(img_np).transpose(2, 0, 1))
        noise_t    = torch.from_numpy(compute_noise_residual(img_np).transpose(2, 0, 1))
        return torch.cat([fft_t, srm_t, dct_t, lbp_t, gabor_t, noise_t], dim=0)  # 40×112×112


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class AIDetectionDataset(Dataset):
    """
    Dual-output dataset returning (spatial_tensor, freq_tensor, label).

    Directory layout expected:
        root/
          ai/    ← AI-generated images  (label=1)
          real/  ← Real photographs     (label=0)

    Train split uses albumentations for rich augmentation including
    ImageCompression, noise injection, and CoarseDropout.  Val/test use
    deterministic resize + normalize only.

    Both branches always see the same augmented version: augmentation is
    applied to the raw numpy array first, then spatial and frequency
    transforms are derived from the same augmented result.
    """

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        root: str,
        split: str = "train",
        spatial_transform: Optional[transforms.Compose] = None,
        fft_transform: Optional[FFTTransform] = None,
    ):
        self.root   = Path(root)
        self.split  = split
        self.size   = cfg.data.image_size
        self.mean   = cfg.data.mean
        self.std    = cfg.data.std

        self.albu_train       = get_albumentations_train_transform(self.size)
        self.deepfake_extra   = get_deepfake_extra_transform()
        self._deepfake_label  = cfg.data.class_to_idx.get("deepfake", 2)
        self.fft_transform = fft_transform or FFTTransform(self.size)

        self._to_tensor_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])

        # FaceAwareCrop — initialized ONCE here, reused in every __getitem__.
        # __getstate__/__setstate__ handle re-creation inside DataLoader workers.
        _tflite = Path(__file__).parent.parent / "outputs" / "face_detector.tflite"
        if _tflite.exists():
            self.face_crop: Optional[FaceAwareCrop] = FaceAwareCrop(
                str(_tflite), confidence=0.4, padding=0.35
            )
        else:
            self.face_crop = None

        self.samples:  List[Tuple[Path, int]] = []
        self.families: List[str]              = []   # parallel to self.samples
        self._load_samples()

    # Manifest lives next to the data/ directory — project root relative.
    _MANIFEST = Path(__file__).parent.parent / "data" / "manifest.csv"

    def _load_samples(self):
        if self._MANIFEST.exists():
            self._load_from_manifest()
        else:
            print(f"[Dataset] manifest.csv bulunamadi, filesystem walk kullaniliyor.")
            self._load_from_filesystem()

        if not self.samples:
            raise RuntimeError(
                f"'{self.split}' split'i icin gorsel bulunamadi "
                f"(manifest: {self._MANIFEST.exists()}, root: {self.root})."
            )

    def _load_from_manifest(self):
        """Read samples from data/manifest.csv filtered by self.split."""
        import csv
        data_root = self._MANIFEST.parent / "processed"   # data/processed/
        with open(self._MANIFEST, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row["split"] != self.split:
                    continue
                img_path = data_root / row["path"]
                self.samples.append((img_path, int(row["label"])))
                self.families.append(row["family"])

    def _load_from_filesystem(self):
        """Fallback: walk class subdirectories under self.root."""
        for class_name, label in cfg.data.class_to_idx.items():
            class_dir = self.root / class_name
            if not class_dir.exists():
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in self.EXTENSIONS:
                    self.samples.append((img_path, label))
                    self.families.append("unknown")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        img_path, label = self.samples[idx]
        pil_img = Image.open(img_path).convert("RGB")

        if self.split == "train":
            # ── Face-aware crop (training only) ─────────────────────────────
            # Pass img_path so FaceAwareCrop can use the precomputed cache.
            # When cache is warm: zero latency (dict lookup).
            # When cache is absent: probability checked FIRST to reduce live
            # MediaPipe calls (main CPU bottleneck).
            if self.face_crop is not None:
                p_crop = 0.60 if label == self._deepfake_label else 0.35
                # Cache path: always try (dict lookup is free)
                # Live detection: only if random check passes
                if self.face_crop._cache is not None:
                    if random.random() < p_crop:
                        face_pil, face_found = self.face_crop(pil_img, img_path)
                        if face_found:
                            pil_img = face_pil
                elif random.random() < p_crop:
                    face_pil, face_found = self.face_crop(pil_img, None)
                    if face_found:
                        pil_img = face_pil

            # ── Albumentations augmentation (returns numpy HxWxC uint8) ─────
            img_np = np.array(pil_img)
            augmented = self.albu_train(image=img_np)["image"]

            # Deepfake-specific extra augmentation: simulate video compression artifacts
            if label == self._deepfake_label:
                augmented = self.deepfake_extra(image=augmented)["image"]

            # Shared augmented image used for BOTH branches
            aug_pil = Image.fromarray(augmented)

            # Spatial: ToTensor + Normalize
            spatial = self._to_tensor_norm(aug_pil)

            # Frequency: FFT on augmented PIL (already 224x224 from RandomResizedCrop)
            freq = self._fft_from_numpy(augmented)

        else:
            # Val / Test: deterministic resize only
            img_np = np.array(
                pil_img.resize((self.size, self.size), Image.BILINEAR)
            )
            pil_resized = Image.fromarray(img_np)
            spatial = self._to_tensor_norm(pil_resized)
            freq    = self._fft_from_numpy(img_np)

        return spatial, freq, label

    def _fft_from_numpy(self, img_np: np.ndarray) -> torch.Tensor:
        """Compute 40-channel (FFT×1 + SRM×30 + DCT×2 + LBP×2 + Gabor×4 + Noise×1) tensor.

        Frequency features are computed at half resolution (112×112) for 4× speed-up.
        Spectral/texture patterns don't require full 224×224 — AdaptiveAvgPool in
        FrequencyBranch handles any spatial size.
        """
        freq_size = self.size // 2  # 112 — 4× faster than 224 with no accuracy loss
        if img_np.shape[0] != freq_size or img_np.shape[1] != freq_size:
            pil = Image.fromarray(img_np).resize((freq_size, freq_size), Image.BILINEAR)
            img_np = np.array(pil)
        magnitude  = compute_fft_magnitude(img_np)
        fft_t      = (torch.from_numpy(magnitude).unsqueeze(0) - 0.5) / 0.5
        srm_t      = torch.from_numpy(compute_srm_residuals(img_np).transpose(2, 0, 1))
        dct_t      = torch.from_numpy(compute_dct_features(img_np).transpose(2, 0, 1))
        lbp_t      = torch.from_numpy(compute_lbp_features(img_np).transpose(2, 0, 1))
        gabor_t    = torch.from_numpy(compute_gabor_features(img_np).transpose(2, 0, 1))
        noise_t    = torch.from_numpy(compute_noise_residual(img_np).transpose(2, 0, 1))
        return torch.cat([fft_t, srm_t, dct_t, lbp_t, gabor_t, noise_t], dim=0)  # 40×H×W

    def get_sample_weights(self, per_source_cap: int = 2000) -> torch.Tensor:
        """
        Per-class AND per-source balanced weights for WeightedRandomSampler.

        weight = class_weight x source_weight
          class_weight  = 1 / class_count
          source_weight = min(1, cap / family_train_count)

        Family assignments come directly from the manifest (data/manifest.csv).
        Sources with >cap training samples are drawn less frequently;
        no data is discarded.
        """
        labels = [s[1] for s in self.samples]
        class_counts = np.bincount(labels, minlength=3)

        family_counts: dict = {}
        for (_, label), fam in zip(self.samples, self.families):
            key = (label, fam)
            family_counts[key] = family_counts.get(key, 0) + 1

        weights = []
        for (_, label), fam in zip(self.samples, self.families):
            class_w  = 1.0 / (class_counts[label] + 1e-6)
            src_cnt  = family_counts[(label, fam)]
            source_w = min(1.0, per_source_cap / src_cnt)
            weights.append(class_w * source_w)

        return torch.tensor(weights, dtype=torch.float)

    def get_class_weights(self) -> torch.Tensor:
        """Legacy alias — use get_sample_weights() for per-source balancing."""
        return self.get_sample_weights()


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def build_dataloaders(
    data_root: str = cfg.data.data_root,
) -> Dict[str, DataLoader]:
    """
    Build train/val/test DataLoaders.

    Train loader uses WeightedRandomSampler to handle class imbalance
    without discarding any samples.
    """
    loaders = {}

    for split in ("train", "val", "test"):
        split_root = Path(data_root) / split
        if not split_root.exists():
            print(f"[WARNING] Split directory not found: {split_root} — skipping.")
            continue

        dataset = AIDetectionDataset(root=str(split_root), split=split)

        nw = cfg.data.num_workers
        persistent = nw > 0

        if split == "train":
            sample_weights = dataset.get_sample_weights(per_source_cap=2000)
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True,
            )
            loaders[split] = DataLoader(
                dataset,
                batch_size=cfg.train.stage1_batch_size,
                sampler=sampler,
                num_workers=nw,
                pin_memory=cfg.data.pin_memory,
                persistent_workers=persistent,
                multiprocessing_context="spawn" if nw > 0 else None,
                drop_last=True,
            )
        else:
            loaders[split] = DataLoader(
                dataset,
                batch_size=cfg.train.stage1_batch_size,
                shuffle=False,
                num_workers=nw,
                pin_memory=cfg.data.pin_memory,
                persistent_workers=persistent,
                multiprocessing_context="spawn" if nw > 0 else None,
            )

        print(f"[Dataset] {split}: {len(dataset)} samples")

    return loaders
