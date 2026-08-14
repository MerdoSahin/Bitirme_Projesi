# Teknik Dokümantasyon
## Yapay Zeka Üretilmiş Görsel Tespiti — Çift-Dal Derin Öğrenme Sistemi

---

## İçindekiler
1. [Proje Genel Bakış](#1-proje-genel-bakış)
2. [Sistem Gereksinimleri](#2-sistem-gereksinimleri)
3. [Dosya Yapısı](#3-dosya-yapısı)
4. [Veri Seti](#4-veri-seti)
5. [Model Mimarisi](#5-model-mimarisi)
6. [Eğitim Pipeline'ı](#6-eğitim-pipelineı)
7. [Kayıp Fonksiyonları](#7-kayıp-fonksiyonları)
8. [Değerlendirme ve Sonuçlar](#8-değerlendirme-ve-sonuçlar)
9. [Grad-CAM Analizi](#9-grad-cam-analizi)
10. [Kritik Bulgular](#10-kritik-bulgular)
11. [Web Uygulaması](#11-web-uygulaması)
12. [Çalıştırma Kılavuzu](#12-çalıştırma-kılavuzu)
13. [Konfigürasyon Referansı](#13-konfigürasyon-referansı)

---

## 1. Proje Genel Bakış

Üretici yapay zeka modellerinin (Stable Diffusion, Midjourney, DALL-E, Deepfake) yaygınlaşmasıyla sahte görsel tespiti kritik bir güvenlik problemi haline gelmiştir. Bu proje, görsellerin **Real (Gerçek)**, **AI-Generated** veya **Deepfake** olup olmadığını tespit eden 3-sınıflı bir derin öğrenme sistemi sunar.

**Temel katkılar:**
- Uzamsal (RGB) ve frekans (FFT/SRM/DCT/LBP/Gabor) özelliklerini birleştiren çift-dal mimari
- CrossAttention ile dinamik dal ağırlıklandırması
- Supervised Contrastive Learning (SupCon) ile artırılmış ayrıştırma kapasitesi
- CrossAttention collapse probleminin keşfi, matematiksel kanıtı ve teşhisi
- Flask tabanlı gerçek zamanlı web uygulaması

---

## 2. Sistem Gereksinimleri

| Bileşen | Gereksinim |
|---|---|
| Python | 3.9+ |
| CUDA | 11.8+ (önerilen) |
| GPU | NVIDIA RTX 3060+ (test: RTX 3060 Laptop) |
| RAM | 16 GB+ |
| Disk | ~20 GB (veri seti dahil) |

**Temel bağımlılıklar:**
```
torch >= 2.0
torchvision
timm                  # EfficientNet-B3
albumentations        # augmentasyon
opencv-python         # görsel işleme, yüz tespiti
scikit-learn          # metrikler
flask                 # web uygulaması
matplotlib, seaborn   # görselleştirme
scipy                 # DCT hesaplama
fpdf2                 # PDF rapor
```

---

## 3. Dosya Yapısı

```
Bitirme2/
├── src/
│   ├── config.py          # Tüm hiperparametreler
│   ├── dataset.py         # Dataset sınıfı, FFTTransform, augmentasyonlar
│   ├── model.py           # DualBranchDetector ve alt modüller
│   ├── train.py           # 2 aşamalı eğitim pipeline'ı
│   ├── evaluate.py        # Metrik hesaplama ve görselleştirme
│   ├── gradcam.py         # Grad-CAM, missed deepfake analizi
│   └── utils.py           # Yardımcı sınıflar
├── app.py                 # Flask web uygulaması
├── main.py                # CLI giriş noktası
├── generate_plots.py      # Grafik üretimi
├── data/
│   ├── processed/
│   │   ├── train/{real, ai, deepfake}/
│   │   ├── val/{real, ai, deepfake}/
│   │   └── test/{real, ai, deepfake}/
│   └── face_box_cache.json
├── outputs/
│   ├── checkpoints/
│   │   ├── best_model_finetuned.pth   ← aktif model (α=0.566, %83.7)
│   │   ├── best_model.pth             ← stage 2 (α=1.0, %79.8)
│   │   └── best_model_stage1.pth
│   ├── plots/
│   ├── gradcam/
│   ├── gradcam_missed_deepfake/
│   └── thresholds.json
└── templates/
    └── index.html
```

---

## 4. Veri Seti

### 4.1 Genel İstatistikler

| Sınıf | Train | Val | Test | Toplam |
|---|---|---|---|---|
| Real | ~22.750 | ~4.875 | ~4.875 | ~32.500 |
| AI | ~22.750 | ~4.875 | ~4.875 | ~32.500 |
| Deepfake | ~22.750 | ~4.875 | ~4.875 | ~32.500 |
| **Toplam** | **~68.250** | **~14.625** | **~14.625** | **~97.500** |

Test seti: 6.902 görsel (modelin hiç görmediği)

### 4.2 Kaynak Dağılımı

**AI Kaynakları:**
| Prefix | Dataset | Model Tipi |
|---|---|---|
| dalle3 | ehristoforu/dalle-3-images | DALL-E 3 |
| flux | bitmind/celeb-a-hq___FLUX.1-dev | FLUX.1-dev (CelebA-HQ) |
| flux_ffhq | bitmind/ffhq-256___FLUX.1-dev | FLUX.1-dev (FFHQ) |
| sdxl | bitmind/ffhq-256___stable-diffusion-xl | Stable Diffusion XL |
| midjourney | ehristoforu/midjourney-images | Midjourney |
| progan | 34data/140k-real-fake-faces-fake | ProGAN |
| realvisxl | bitmind/bm-realvisxl | RealVisXL |
| mobius | bitmind/bm-mobius | Mobius |
| ldm | bitmind/DiffFace-LDM | DiffFace-LDM |
| dalle2 | SDbiaseval/dalle2-faces | DALL-E 2 |
| ideogram | bitmind/ideogram-27k | Ideogram |
| pixart | PixArt-alpha/PixArt-Eval-30K | PixArt-Alpha (DiT) |
| diffdb | poloclub/diffusiondb | DiffusionDB (çeşitli) |

**Real Kaynakları:**
| Prefix | Dataset | İçerik |
|---|---|---|
| ffhq_real | bitmind/ffhq-256 | FFHQ yüzler |
| celeba_real | bitmind/celeb-a-hq | CelebA-HQ yüzler |
| celeba2_real | flwrlabs/celeba | CelebA çeşitli |
| human_real | mattmdjaga/human_parsing_dataset | İnsan figürlü iç/dış mekan |
| coco2_real | detection-datasets/coco | COCO günlük hayat |
| flickr_real | jxie/flickr8k | Flickr çeşitli |
| flickr30k | nlphuji/flickr30k | Flickr30k çeşitli |

**Deepfake Kaynakları:**
| Prefix | Dataset | Tip |
|---|---|---|
| deepfake | Computational-Robot/deepfakes | Yüz manipülasyonu |
| dfswap | kenjon/deep-fake-face-swap | Yüz değiştirme |
| openrl_df | openrl deepfake | Geniş açı, tam vücut (**en zor**) |

### 4.3 Sınıf Dengesi

Veri seti bilinçli olarak 1:1:1 oranında dengelenmiştir. Eğitim sırasında `WeightedRandomSampler` kullanılarak her batch'te sınıf dağılımı korunur.

### 4.4 Yüz Tespiti ve Kırpma

`FaceAwareCrop` sınıfı (src/dataset.py):
- **Öncelik 1:** Önceden hesaplanmış cache (`data/face_box_cache.json`, 75.603 kayıt)
- **Öncelik 2:** MediaPipe Tasks API (yüksek doğruluk)
- **Öncelik 3:** Haar Cascade fallback

Cache key formatı: `split/class/filename.jpg` (forward slash, data/processed/ rölatif)

---

## 5. Model Mimarisi

### 5.1 Genel Yapı

```
                      Giriş Görseli [B, 3, 224, 224]
                          /                    \
             Uzamsal Dal                   Frekans Dalı
         (EfficientNet-B3)           (SpectralCNN 40-kanal)
               |                              |
          [B, 1536]                       [B, 256]
                          \                    /
                    CrossAttentionFusion
                    α = sigmoid((q·k) / √128)
                    gated_spatial = α × spatial
                    gated_freq    = (1−α) × freq
                              |
                          [B, 512]
                        Classifier
                    512 → 128 → 3 sınıf
                    (real=0, ai=1, deepfake=2)
                              |
                    Projection Head (eğitimde)
                    512 → 256 → 128 (L2-normalize)
                    (SupCon Loss için)
```

### 5.2 Uzamsal Dal — EfficientNet-B3

**Dosya:** `src/model.py` → `SpatialBranch`

```python
backbone = timm.create_model("efficientnet_b3", pretrained=True,
                              num_classes=0, global_pool="")
pool = nn.AdaptiveAvgPool2d(1)
```

- ImageNet pretrained, ~12M parametre
- `global_pool=""` → spatial feature maps korunur [B, 1536, H, W]
- `AdaptiveAvgPool2d(1)` → pooled features [B, 1536]
- Stage-1'de tüm backbone dondurulur
- Stage-2'de `unfreeze_last_n_blocks(n=3)` ile son 3 blok, `conv_head` ve `bn2` açılır
- Forward: `(pooled [B,1536], feat_maps [B,1536,H,W])` döner (feat_maps Grad-CAM için)

### 5.3 Frekans Dalı — SpectralCNN

**Dosya:** `src/model.py` → `FrequencyBranch`

**Giriş:** 40-kanal tensor [B, 40, 112, 112]

| Kanal | İçerik | Hesaplama |
|---|---|---|
| 0 | FFT log-magnitude | `log(1 + |FFT(gray)|)`, normalize `(x-0.5)/0.5` |
| 1-30 | SRM gürültü artıkları | 30 adet yüksek-geçiren filtre (8 grup) |
| 31-32 | DCT blok enerjisi | 8×8 blok DCT, ortalama ve standart sapma |
| 33-34 | LBP doku | radius=1 ve radius=2 Local Binary Pattern |
| 35-38 | Gabor filtre bankası | 4 yön (0°, 45°, 90°, 135°), σ=3, λ=8 |
| 39 | Gaussian gürültü artığı | gray - GaussianBlur(gray, σ=1) |

**Mimari:**
```
SpectralCNNBlock(40→32,  drop_path=0.00)
MaxPool2d(2)  → 56×56
SpectralCNNBlock(32→64,  drop_path=0.05)
MaxPool2d(2)  → 28×28
SpectralCNNBlock(64→128, drop_path=0.10)
MaxPool2d(2)  → 14×14
SpectralCNNBlock(128→256,drop_path=0.15)
MaxPool2d(2)  → 7×7
SEBlock(256)               ← kanal dikkat
AdaptiveAvgPool2d(1)       → [B, 256]
```

**SpectralCNNBlock:** `Conv2d(3×3) → BN → StochasticDepth + Shortcut → ReLU`
Shortcut: in_ch ≠ out_ch ise 1×1 Conv projeksiyon, aksi halde identity

**SEBlock (Squeeze-and-Excitation):**
```
GlobalAvgPool → [B, C]
Linear(C → C/4) → ReLU → Linear(C/4 → C) → Sigmoid
x × e          → kanal ağırlıklandırma
```

**Grad-CAM hedef katmanı:** `features[6]` (SpectralCNNBlock 128→256)

### 5.4 CrossAttention Fusion

**Dosya:** `src/model.py` → `CrossAttentionFusion`

```python
q = Linear(1536, 128)(spatial_feat)        # [B, 128]
k = Linear(256, 128)(freq_feat)             # [B, 128]
α = sigmoid((q * k).sum(dim=-1) / √128)    # [B, 1]

gated_spatial = α × spatial_feat           # [B, 1536]
gated_freq    = (1−α) × freq_feat          # [B, 256]

fused = concat([gated_spatial, gated_freq]) # [B, 1792]
out   = LayerNorm(GELU(Linear(1792→512))) # [B, 512]
```

**α yorumlama:**
- α → 1.0: Uzamsal dal baskın, frekans dalı bastırılmış
- α → 0.0: Frekans dalı baskın
- α ≈ 0.5: Dengeli kullanım (ideal)

`last_alpha`: Her forward geçişinde güncellenir, post-hoc analiz için

### 5.5 Classifier

```python
nn.Sequential(
    nn.Dropout(p=0.5),
    nn.Linear(512, 128),
    nn.ReLU(inplace=True),
    nn.Dropout(p=0.3),
    nn.Linear(128, 3),      # real=0, ai=1, deepfake=2
)
```

Xavier uniform initialization.

### 5.6 Projection Head (SupCon için)

```python
nn.Sequential(
    nn.Linear(512, 256),
    nn.ReLU(inplace=True),
    nn.Linear(256, 128),
)
# + F.normalize(z, dim=-1)   ← L2 normalize
```

Sadece Stage-1 ve Stage-2 eğitiminde kullanılır. `forward_with_proj()` ile çağrılır.

### 5.7 Model Parametreleri

| Bileşen | Parametre sayısı |
|---|---|
| EfficientNet-B3 | ~12.2M |
| SpectralCNN (40ch) | ~1.1M |
| CrossAttention + Classifier | ~1.0M |
| Projection Head | ~0.2M |
| **Toplam** | **~14.5M** |

---

## 6. Eğitim Pipeline'ı

### 6.1 Üç Aşamalı Strateji

#### Stage 1: Classifier Warm-up (15 epoch)
```
Frozen:    EfficientNet-B3 backbone (tüm parametreler)
Eğitilen:  FrequencyBranch + CrossAttentionFusion + Classifier + ProjectionHead
Batch:     32
LR:        1e-3 (AdamW, weight_decay=1e-4)
Scheduler: CosineAnnealingLR (T_max=15, eta_min=1e-6)
Warmup:    3 epoch (LR lineer artış)
Loss:      0.70 × FocalCE + 0.30 × SupCon
Early stop: patience=5, min_delta=0.002
```

**Amaç:** Backbone'un pretrained ağırlıklarını bozmadan fusion+classifier katmanlarını hızla optimize etmek.

#### Stage 2: Fine-tuning (25 epoch)
```
Frozen:    EfficientNet-B3'ün ilk blokları
Eğitilen:  Son 3 EfficientNet bloğu + conv_head + bn2 + frekans dalı + fusion + classifier
Batch:     16
LR:        1e-4 (backbone), 5e-5 (frekans dalı)
Scheduler: CosineAnnealingLR (T_max=25, eta_min=1e-7)
Loss:      0.50 × FocalCE + 0.50 × SupCon
Early stop: patience=8, min_delta=1e-4
AMP:       torch.amp.autocast("cuda") + GradScaler
```

**Amaç:** Pretrained özelliklerin AI görsel tespiti domain'ine yavaş adaptasyonu. Discriminative learning rate: backbone için daha düşük LR.

#### Fine-tune (10 epoch)
```
Eğitilen:  Tüm parametreler
Batch:     16
Loss:      FocalCE + SupCon (aynı ağırlıklar)
Augmentasyon: MixUp (α=0.4, p=0.3) + CutMix (α=1.0, p=0.3)
Deepfake ek aug: ImageCompression(30-80) + GaussianBlur/Downscale + BrightnessContrast
```

**Amaç:** Genel genelleme kapasitesini artırma, Deepfake sınıfına özel kompresyon artıkları ekleme.

### 6.2 Augmentasyon Stratejisi

**Albumentations pipeline (train):**
```python
RandomResizedCrop(224, scale=(0.6, 1.0))
HorizontalFlip(p=0.5)
VerticalFlip(p=0.1)
Rotate(limit=15, p=0.3)
ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)
ToGray(p=0.05)
GaussNoise(p=0.2)
ISONoise(p=0.15)
JpegCompression(quality_range=(60, 95), p=0.3)
ChromaticAberration(p=0.2)
Downscale(scale_range=(0.5, 0.9), p=0.2)
CoarseDropout(num_holes=(1,5), hole_height=(8,28), p=0.3)
```

**Deepfake-spesifik ek augmentasyon:**
```python
ImageCompression(quality_range=(30, 80), p=0.85)  # H.264/H.265 simülasyonu
OneOf([GaussianBlur, Downscale(0.4, 0.75)], p=0.65)
RandomBrightnessContrast(0.15, p=0.4)
```

### 6.3 MixUp ve CutMix

Her batch'e `p=0.3` olasılıkla uygulanır (birbirini dışlar):

**MixUp:** `x̃ = λx_i + (1-λ)x_j`, `ỹ = λy_i + (1-λ)y_j`, λ~Beta(α=0.4)

**CutMix:** Rastgele bir bölge başka örnekten yapıştırılır, etiket piksel oranına göre karıştırılır

---

## 7. Kayıp Fonksiyonları

### 7.1 Focal Loss

**Dosya:** `src/train.py` → `FocalLoss`

```
FL(p_t) = −α_t × (1 − p_t)^γ × log(p_t)
```

- γ=2.0: Kolay örneklerin ağırlığını düşürür, zor örneklere odaklanır
- α=0.25: AI sınıfı için pozitif sınıf ağırlığı
- label_smoothing=0.1

### 7.2 Supervised Contrastive Loss (SupCon)

**Dosya:** `src/train.py` → `SupConLoss`

```
L_SupCon = Σ_{i∈I} (−1/|P(i)|) × Σ_{p∈P(i)} log(
    exp(z_i·z_p / τ) / Σ_{a∈A(i)} exp(z_i·z_a / τ)
)
```

- τ (temperature) = 0.1
- P(i): aynı sınıftan pozitif örnekler
- A(i): tüm diğer örnekler (negatifler dahil)
- z_i: L2-normalize edilmiş projection head çıktısı [B, 128]

### 7.3 Toplam Kayıp

```
Stage 1: L = 0.70 × FocalCE + 0.30 × SupCon
Stage 2: L = 0.50 × FocalCE + 0.50 × SupCon
```

MixUp/CutMix aktifken kayıp iki kez hesaplanır (her etiket için) ve interpolasyon ağırlıklarıyla birleştirilir.

---

## 8. Değerlendirme ve Sonuçlar

### 8.1 Final Model Metrikleri (best_model_finetuned.pth)

| Metrik | Değer |
|---|---|
| Test Accuracy | **%83.70** |
| F1-macro | **%83.24** |
| Real Precision | %73.43 |
| Real Recall | %91.46 |
| Real F1 | %81.44 |
| AI Precision | %88.50 |
| AI Recall | %96.93 |
| AI F1 | %92.52 |
| Deepfake Precision | %99.17 |
| Deepfake Recall | %62.63 |
| Deepfake F1 | %76.77 |
| Cross-attn α (ortalama) | 0.566 |

### 8.2 Confusion Matrix

|  | Pred: Real | Pred: AI | Pred: Deepfake |
|---|---|---|---|
| **True: Real** | **2100** | 185 | 11 |
| **True: AI** | 66 | **2239** | 5 |
| **True: Deepfake** | 739 | 119 | **1438** |

**Gözlem:** En büyük hata tipi Deepfake→Real (739 örnek, %32.2). Bu örneklerin büyük çoğunluğu openrl_df kaynağından gelen geniş açı/tam vücut deepfake görselleridir.

### 8.3 Checkpoint Karşılaştırması

| Checkpoint | Epoch/Aşama | Accuracy | Deepfake Recall | α |
|---|---|---|---|---|
| best_model_stage1.pth | Epoch 11, Stage 1 | — | — | — |
| best_model.pth | Epoch 14, Stage 2 | %79.83 | %49.52 | 1.000 (collapse) |
| **best_model_finetuned.pth** | Epoch 10, Fine-tune | **%83.70** | **%62.63** | **0.566** |

### 8.4 Test-Time Augmentation (TTA)

Web uygulamasında 10 görünüm üzerinden softmax ortalama alınır:
1. Orijinal görsel
2. Yatay flip
3. 90° rotasyon
4. 270° rotasyon
5. Parlaklık +%15
6. Parlaklık -%15
7. Kontrast +%15
8. Kontrast -%15
9. Merkez kırpma (%90)
10. Keskinleştirme ×2

---

## 9. Grad-CAM Analizi

### 9.1 Yöntem

**Dosya:** `src/gradcam.py` → `GradCAM`

Grad-CAM (Selvaraju et al., 2017) adımları:
1. Forward geçişi → hedef katman aktivasyonları A^k [H, W]
2. Backpropagation → gradyanlar ∂y^c/∂A^k
3. Global avg-pool → önem ağırlıkları α^k = (1/Z) ΣΣ ∂y^c/∂A^k
4. Ağırlıklı toplam + ReLU: L^c = ReLU(Σ_k α^k × A^k)
5. Girdi çözünürlüğüne upsample

**Hedef katmanlar:**
- Uzamsal: `model.spatial_branch.backbone.blocks[-1]` (EfficientNet-B3 son blok)
- Frekans: `model.frequency_branch.features[6]` (SpectralCNNBlock 128→256, SEBlock öncesi)

### 9.2 Missed Deepfake Analizi

**Komut:** `python main.py --mode missed_deepfake --n_gradcam 16`

**Çıktı dizini:** `outputs/gradcam_missed_deepfake/`

Her kaçan deepfake (Deepfake→Real yanlış tahmin) için 6-panel görsel:

```
[Orijinal Görsel]     [Spatial→deepfake]  [Freq→deepfake]
[FFT Magnitude]       [Spatial→real]      [Freq→real]
```

- Üst satır: Deepfake sınıfı aktivasyonu (model neye bakmalıydı?)
- Alt satır: Real sınıfı aktivasyonu (neden yanlış tahmin etti?)

**Alpha karşılaştırma grafiği:** `alpha_comparison.png`
TP deepfake vs FN deepfake için cross-attention α dağılımı histogramı

---

## 10. Kritik Bulgular

### 10.1 CrossAttention Collapse (Stage 2 Modeli)

**Bulgu:** Stage 2 eğitimi sonrası `best_model.pth` için tüm örneklerde α=1.0000 (std=0.0000).

**Matematiksel kanıt:**
```
gated_freq = (1 − α) × freq_feat

∂loss/∂freq_feat = ∂loss/∂fused × ∂fused/∂freq_feat
                 = ∂loss/∂fused × (1 − α)
                 ≈ 0   (α=1.0 iken)
```

Frekans dalı eğitim boyunca sıfıra yakın gradient aldı → anlamsız özellikler öğrendi.

**Neden oldu?**
1. EfficientNet-B3 ImageNet pretrained olarak başladı → Stage-1'de hızla baskın çıktı
2. CrossAttention α → 1.0'a yakınsadı (spatial yeterli sinyal veriyordu)
3. Gradient kısır döngüsü: α büyüdükçe freq branch gradient alamadı, gradient alamayınca gelişemedi

### 10.2 Teşhis Testi Sonuçları

Inference'ta `max_alpha` zorlaması (model yeniden eğitilmedi):

| max_alpha | Deepfake Recall | Açıklama |
|---|---|---|
| 1.0 (serbest) | %49.52 | Sadece spatial branch |
| 0.5 | %0.04 | Freq branch anlamsız özellikler öğrenmiş |
| 0.2 | %0.00 | Her şey "real" tahmin ediliyor |
| 0.0 (sadece freq) | %0.00 | Freq branch tamamen işlevsiz |

**Sonuç:** Stage 2 modelinde frekans dalı tespit için değersiz hale gelmiş.

### 10.3 Fine-tune ile İyileşme

Fine-tune aşamasında CrossAttention kendi kendine dengelendi:

| Model | α | Deepfake Recall | Accuracy |
|---|---|---|---|
| Stage 2 (best_model.pth) | 1.000 | %49.52 | %79.83 |
| Fine-tune (best_model_finetuned.pth) | **0.566** | **%62.63** | **%83.70** |

Fine-tune'da MixUp/CutMix ve düşük LR ile eğitim, CrossAttention'ın dengelenmesine yol açmış olabilir. α=0.566 dengeli bir kullanımı gösterir (frekans dalı aktif ve katkıda bulunuyor).

### 10.4 Deepfake Recall Alt Sınırı

%62.63 recall ile hâlâ 739 deepfake "real" olarak sınıflandırılmaktadır. Başarısız örneklerin büyük çoğunluğu openrl_df kaynağından gelmektedir:
- Geniş açı çekim → yüz küçük veya yok
- Yüz düzeyindeki deepfake artefaktları görülmüyor
- Model arka plan/vücut özelliklerine bakıyor, sinyal zayıf

### 10.5 Önerilen Çözümler

**1. Auxiliary Frequency Loss (en etkili):**
```python
freq_logits = aux_classifier(freq_feat)  # [B, 3]
total_loss = 0.6 × main_loss + 0.4 × CE(freq_logits, labels) + w × SupCon
```
Frekans dalının kendi başına sınıflandırma yapmasını garanti eder, α→1 collapse imkânsız hale gelir.

**2. ConcatFusion (basit, güvenilir):**
```python
fused = out_proj(concat([spatial_feat, freq_feat]))
```
CrossAttention kaldırılır, her iki dal her zaman gradient alır.

**3. Veri artırma:**
Daha fazla geniş açı/tam vücut deepfake verisi eklenmesi openrl_df zayıflığını giderir.

---

## 11. Web Uygulaması

### 11.1 Genel Bakış

**Dosya:** `app.py`
**Framework:** Flask 2.2.5
**Adres:** http://127.0.0.1:5001

### 11.2 Endpoint'ler

| Endpoint | Method | Açıklama |
|---|---|---|
| `/` | GET | Ana sayfa (index.html) |
| `/predict` | POST | Görsel analiz (multipart/form-data) |
| `/dataset_info` | GET | Veri seti kaynak istatistikleri |
| `/model_info` | GET | Model parametre bilgisi |
| `/benchmark` | GET | Performans benchmark (outputs/benchmark.json) |
| `/generate_report` | POST | PDF adli rapor oluşturma |

### 11.3 Tahmin Pipeline'ı (/predict)

```
1. EXIF analizi        → kamera metaverisi kontrolü
2. Görsel yükleme      → PIL Image
3. Yüz tespiti         → Haar Cascade (MediaPipe yoksa)
4. TTA predict          → 10 görünüm, softmax ortalaması
5. Köşe kırpma          → 4 köşe crop, quick_predict, %50 harmanlama
6. Karar eşiği          → AI_THRESHOLD=0.51, DEEPFAKE_THRESHOLD=0.09
7. EXIF guard           → kamera EXIF varsa eşik 0.85'e çekilir
8. Grad-CAM            → uzamsal ve frekans aktivasyon haritaları
9. FFT görselleştirme  → ch0 magnitude haritası
10. Radyal spektrum    → güç spektrumu grafiği
```

### 11.4 EXIF Kamera Koruması

iPhone/Android fotoğrafları `Make`, `Model` ve `DateTimeOriginal` EXIF alanları taşır. Bu üç alan birlikte mevcutsa AI/Deepfake eşiği 0.85'e çekilir — yanlış pozitif oranını düşürür.

### 11.5 Karar Mekanizması

```python
if prob_deepfake >= DEEPFAKE_THRESHOLD and prob_deepfake > prob_real:
    prediction = "Deepfake"
elif prob_ai >= AI_THRESHOLD and prob_ai > prob_real:
    prediction = "AI Generated"
else:
    prediction = "Real Photo"
```

Her iki koşul sağlanırsa en yüksek olasılıklı sınıf seçilir.

### 11.6 PDF Rapor

`/generate_report` endpoint'i fpdf2 kütüphanesi ile adli bilişim tarzında Türkçe PDF üretir:
- Karar özeti ve olasılık tablosu
- FFT frekans spektrum analizi
- SRM piksel gürültü analizi
- Grad-CAM aktivasyon yorumu
- Görsel kanıtlar (6 görsel)
- Sorumlu kullanım beyanı

---

## 12. Çalıştırma Kılavuzu

### 12.1 Ortam Kurulumu

```powershell
cd "C:\Users\Mert Can\Desktop\Bitirme2"
$env:PYTHONIOENCODING = "utf-8"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
```

### 12.2 Eğitim

```powershell
# Tam pipeline (Stage 1 + Stage 2)
& "C:\Users\Mert Can\anaconda3\python.exe" -X utf8 main.py --mode train

# Stage 2'den devam
& "C:\Users\Mert Can\anaconda3\python.exe" -X utf8 main.py --mode train --stage 2

# Belirli checkpoint'ten değerlendirme
& "C:\Users\Mert Can\anaconda3\python.exe" -X utf8 main.py --mode eval `
    --checkpoint outputs/checkpoints/best_model_finetuned.pth
```

### 12.3 Grad-CAM Analizi

```powershell
# Genel Grad-CAM (16 örnek)
& "C:\Users\Mert Can\anaconda3\python.exe" -X utf8 main.py --mode gradcam --n_gradcam 16

# Kaçan deepfake analizi (6-panel + α histogram)
& "C:\Users\Mert Can\anaconda3\python.exe" -X utf8 main.py --mode missed_deepfake --n_gradcam 16
```

### 12.4 Web Uygulaması

```powershell
& "C:\Users\Mert Can\anaconda3\python.exe" -X utf8 app.py
# → http://127.0.0.1:5001
```

### 12.5 Grafik Üretimi

```powershell
& "C:\Users\Mert Can\anaconda3\python.exe" -X utf8 generate_plots.py
```

### 12.6 Çalışma Modları

| `--mode` | Açıklama |
|---|---|
| `train` | Stage 1 + Stage 2 eğitimi |
| `eval` | Checkpoint değerlendirmesi |
| `gradcam` | Genel Grad-CAM analizi |
| `missed_deepfake` | Kaçan deepfake teşhis analizi |
| `fft_analysis` | FFT spektrum karşılaştırması |

---

## 13. Konfigürasyon Referansı

**Dosya:** `src/config.py`

### DataConfig

| Parametre | Değer | Açıklama |
|---|---|---|
| data_root | data/processed | İşlenmiş veri kök dizini |
| image_size | 224 | Uzamsal giriş boyutu |
| num_workers | 2 | DataLoader worker sayısı |
| train_ratio | 0.70 | Eğitim oranı |
| classes | [real, ai, deepfake] | Sınıf isimleri |
| class_to_idx | {real:0, ai:1, deepfake:2} | Sınıf-indeks eşlemesi |

### ModelConfig

| Parametre | Değer | Açıklama |
|---|---|---|
| backbone | efficientnet_b3 | timm model ismi |
| spatial_feature_dim | 1536 | EfficientNet-B3 çıktı boyutu |
| freq_in_channels | 40 | Frekans dalı giriş kanalı |
| freq_feature_dim | 256 | SpectralCNN çıktı boyutu |
| fusion_hidden_dim | **512** | CrossAttention çıktı boyutu |
| fusion_dropout | 0.5 | Fusion dropout oranı |
| classifier_hidden_dim | 128 | Ara katman boyutu |
| classifier_dropout | 0.3 | Classifier dropout oranı |
| num_classes | 3 | Sınıf sayısı |
| proj_dim | 128 | SupCon projeksiyon boyutu |

### TrainConfig

| Parametre | Değer | Açıklama |
|---|---|---|
| stage1_epochs | 15 | Stage 1 epoch sayısı |
| stage1_lr | 1e-3 | Stage 1 öğrenme hızı |
| stage2_epochs | 25 | Stage 2 epoch sayısı |
| stage2_lr | 1e-4 | Stage 2 öğrenme hızı |
| unfreeze_last_n_blocks | 3 | Açılan EfficientNet blok sayısı |
| scheduler | cosine | LR scheduler türü |
| warmup_epochs | 3 | Warmup süresi |
| label_smoothing | 0.1 | Label smoothing faktörü |
| focal_gamma | 2.0 | Focal Loss γ |
| focal_alpha | 0.25 | Focal Loss α |
| supcon_weight_stage1 | 0.30 | Stage 1 SupCon ağırlığı |
| supcon_weight_stage2 | 0.50 | Stage 2 SupCon ağırlığı |
| supcon_temperature | 0.1 | SupCon sıcaklık parametresi |

---

*Son güncelleme: Haziran 2026*
*Model: best_model_finetuned.pth (epoch 10, fine-tune aşaması)*
