"""
DualBranchDetector → ONNX → INT8 quantization pipeline.

Çıktılar:
  outputs/model.onnx          (FP32)
  outputs/model_int8.onnx     (INT8 quantized)

Kullanım:
    python export_onnx.py
"""
import os, sys, json
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.model import DualBranchDetector
from src.utils import get_device

CHECKPOINT   = ROOT / "outputs/checkpoints/best_model.pth"
ONNX_FP32    = ROOT / "outputs/model.onnx"
ONNX_INT8    = ROOT / "outputs/model_int8.onnx"
ONNX_META    = ROOT / "outputs/onnx_meta.json"


# ── 1. Model yükle ────────────────────────────────────────────────────────────
def load_model(device):
    print("[1/4] Model yükleniyor...")
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)

    model = DualBranchDetector(freeze_backbone=False, num_classes=3)
    state = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt))
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    thr_file = ROOT / "outputs/thresholds.json"
    if thr_file.exists():
        with open(thr_file) as f:
            thr = json.load(f)
        ai_thr = float(thr.get("ai_threshold", 0.40))
        df_thr = float(thr.get("deepfake_threshold", 0.40))
    else:
        ai_thr = float(ckpt.get("ai_threshold", 0.40))
        df_thr = float(ckpt.get("deepfake_threshold", 0.40))

    meta = {
        "ai_threshold":        ai_thr,
        "deepfake_threshold":  df_thr,
        "temperature_real":    float(ckpt.get("temperature_real",    ckpt.get("temperature", 1.0))),
        "temperature_ai":      float(ckpt.get("temperature_ai",      ckpt.get("temperature", 1.0))),
        "temperature_deepfake":float(ckpt.get("temperature_deepfake",ckpt.get("temperature", 1.0))),
    }
    return model, meta


# ── 2. ONNX FP32 export ───────────────────────────────────────────────────────
def export_fp32(model, device):
    print("[2/4] ONNX FP32 export ediliyor...")

    # Dummy inputs (batch=1)
    spatial_dummy = torch.randn(1, 3, 224, 224, device=device)
    freq_dummy    = torch.randn(1, 40, 112, 112, device=device)

    ONNX_FP32.parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        torch.onnx.export(
            model,
            (spatial_dummy, freq_dummy),
            str(ONNX_FP32),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["spatial", "freq"],
            output_names=["logits"],
            dynamic_axes={
                "spatial": {0: "batch_size"},
                "freq":    {0: "batch_size"},
                "logits":  {0: "batch_size"},
            },
            verbose=False,
        )

    size_mb = ONNX_FP32.stat().st_size / 1e6
    print(f"   FP32 ONNX: {ONNX_FP32}  ({size_mb:.1f} MB)")
    return size_mb


# ── 3. ONNX doğrulama ─────────────────────────────────────────────────────────
def verify_onnx(model, device):
    print("[3/4] ONNX doğrulanıyor...")
    try:
        import onnxruntime as ort
    except ImportError:
        print("   onnxruntime bulunamadı, atlıyorum.")
        return False

    sess = ort.InferenceSession(str(ONNX_FP32), providers=["CPUExecutionProvider"])

    spatial_np = np.random.randn(1, 3, 224, 224).astype(np.float32)
    freq_np    = np.random.randn(1, 40, 112, 112).astype(np.float32)

    # PyTorch referans
    with torch.no_grad():
        ref = model(
            torch.from_numpy(spatial_np).to(device),
            torch.from_numpy(freq_np).to(device),
        ).cpu().numpy()

    # ONNX çıktısı
    ort_out = sess.run(None, {"spatial": spatial_np, "freq": freq_np})[0]

    max_diff = np.abs(ref - ort_out).max()
    print(f"   Max output diff (PyTorch vs ONNX): {max_diff:.2e}")
    if max_diff < 1e-3:
        print("   OK — çıktılar eşleşiyor.")
        return True
    else:
        print("   UYARI: fark büyük, export'u kontrol et.")
        return False


# ── 4. INT8 quantization ──────────────────────────────────────────────────────
def quantize_int8():
    print("[4/4] INT8 quantization...")
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        print("   onnxruntime.quantization bulunamadı — 'pip install onnxruntime' çalıştırın.")
        return False

    quantize_dynamic(
        str(ONNX_FP32),
        str(ONNX_INT8),
        weight_type=QuantType.QInt8,
    )

    fp32_mb = ONNX_FP32.stat().st_size  / 1e6
    int8_mb = ONNX_INT8.stat().st_size  / 1e6
    ratio   = (1 - int8_mb / fp32_mb) * 100
    print(f"   INT8 ONNX: {ONNX_INT8}")
    print(f"   FP32: {fp32_mb:.1f} MB  →  INT8: {int8_mb:.1f} MB  (-%{ratio:.0f})")
    return True


# ── hız karşılaştırması ───────────────────────────────────────────────────────
def benchmark_speed():
    import time
    try:
        import onnxruntime as ort
    except ImportError:
        return

    print("\n── Hız karşılaştırması (CPU, batch=1, N=50) ──")
    spatial_np = np.random.randn(1, 3, 224, 224).astype(np.float32)
    freq_np    = np.random.randn(1, 40, 112, 112).astype(np.float32)

    def bench(path, label):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        # warmup
        for _ in range(3):
            sess.run(None, {"spatial": spatial_np, "freq": freq_np})
        t0 = time.perf_counter()
        for _ in range(50):
            sess.run(None, {"spatial": spatial_np, "freq": freq_np})
        ms = (time.perf_counter() - t0) / 50 * 1000
        print(f"   {label:12s}: {ms:.1f} ms/image")

    bench(ONNX_FP32, "FP32")
    if ONNX_INT8.exists():
        bench(ONNX_INT8, "INT8")


def main():
    device = torch.device("cpu")  # ONNX export CPU'da yapılır
    print(f"Device: {device}")

    model, meta = load_model(device)
    fp32_mb = export_fp32(model, device)
    ok = verify_onnx(model, device)
    int8_ok = quantize_int8()
    benchmark_speed()

    # Meta kaydet
    int8_mb = ONNX_INT8.stat().st_size / 1e6 if ONNX_INT8.exists() else None
    meta.update({
        "fp32_onnx":    str(ONNX_FP32),
        "int8_onnx":    str(ONNX_INT8) if int8_ok else None,
        "fp32_size_mb": fp32_mb,
        "int8_size_mb": int8_mb,
        "verified":     ok,
    })
    with open(ONNX_META, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nMeta: {ONNX_META}")


if __name__ == "__main__":
    main()
